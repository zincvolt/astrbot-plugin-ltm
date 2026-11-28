"""Long-term memory for QQ chats, tuned for a capable LLM on a budget.

Design goals (v4 rewrite, 2026-11-20):

1. Few LLM calls. The old version scanned every 90s and could fire dozens of
   DeepSeek calls per hour, most of which came back empty. Now the scanner
   only accumulates messages; a person is only sent to the model when a real
   batch has piled up (>= MIN_BATCH usable lines) or a lot of time passed.
   Group replies never trigger extraction directly.
2. Slot-keyed storage. Identity-type slots (name/age/location/identity/pet/
   relation) keep exactly one live row per slot; a new value supersedes the
   old one. This kills the "养了只傻猫 / 骚猫 / 乐子猫" duplicate swarm that
   wording drift used to slip past embedding dedupe.
3. The model sees what is already known, so it stops re-extracting facts.
4. JSON output. A capable model returns clean JSON; no more verbatim
   grounding of tiny snippets and no rule-based miner fallback.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import math
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from astrbot.api import logger, star
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import LLMResponse, ProviderRequest

def _detect_root() -> Path:
    """Locate the project root so the plugin works outside this machine.

    Returns:
        Directory containing ``data/`` and ``apps/AstrBot/``.
    """
    env = os.environ.get("QQNTBOT_ROOT", "").strip()
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data").is_dir() and (parent / "apps" / "AstrBot").is_dir():
            return parent
    # 标准布局：<root>/apps/AstrBot/data/plugins/<plugin>/main.py
    return here.parents[4] if len(here.parents) > 4 else here.parent


# 指令自声明：/权限 列表 按插件分组展示用（插件开发规范要求，见 docs/PLUGIN-DEV.md）
DECLARED_COMMANDS: dict[str, tuple[str, str]] = {
    "/记忆 <内容>": ("记一条长期记忆", "公开"),
    "/记忆 去重": ("立即跑一次全库记忆去重（大模型判重）", "管理"),
    "/记忆 清理": ("立即按槽位保质期清理过期记忆（标记后物理删除，删前归档）", "管理"),
    "/忘记 <关键词>": ("删除匹配的长期记忆", "公开"),
}

ROOT = _detect_root()

# ---------- 直连 token 账本（与 dashboard 共享 ltm_usage.json）----------
# 第三方模式下抽取/去重走 httpx 直连、不经 provider，apimode 统计不到，
# 这里自己记账并接受每日额度闸（dashboard 可调，超额时抽取优雅跳过）。
USAGE_FILE = ROOT / "data" / "ltm_usage.json"
_USAGE_CACHE: dict = {"mtime": 0.0, "data": {}}


def _today_key() -> str:
    return time.strftime("%Y%m%d")


def _load_usage() -> dict:
    global _USAGE_CACHE
    try:
        stat = USAGE_FILE.stat()
    except OSError:
        return {"date": _today_key(), "tokens": 0, "daily_limit": 100000, "enabled": True}
    if _USAGE_CACHE["data"] and stat.st_mtime == _USAGE_CACHE["mtime"]:
        data = dict(_USAGE_CACHE["data"])
    else:
        try:
            data = json.loads(USAGE_FILE.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            data = {}
        _USAGE_CACHE = {"mtime": stat.st_mtime, "data": dict(data)}
    data.setdefault("daily_limit", 100000)
    data.setdefault("enabled", True)
    if data.get("date") != _today_key():
        data["date"] = _today_key()
        data["tokens"] = 0
    return data


def _quota_ok() -> bool:
    d = _load_usage()
    if not d.get("enabled", True):
        return False
    limit = int(d.get("daily_limit") or 0)
    if limit and int(d.get("tokens") or 0) >= limit:
        return False
    return True


def _add_usage(tokens: int) -> None:
    if tokens <= 0:
        return
    d = _load_usage()
    d["date"] = _today_key()
    d["tokens"] = int(d.get("tokens") or 0) + int(tokens)
    try:
        USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        USAGE_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        _USAGE_CACHE = {"mtime": USAGE_FILE.stat().st_mtime, "data": dict(d)}
    except OSError as exc:
        logger.warning(f"[ltm] usage ledger write failed: {exc}")


# 权限：优先用 access 统一判定，单拎时自动降级为本地名单（也能用）
sys.path.insert(0, str(Path(__file__).parent.parent / "astrbot_plugin_access"))
try:
    from unified_perm import is_admin as _is_admin
except ImportError:
    _STANDALONE_ADMINS = {"1154487120"}

    def _is_admin(event):  # noqa: F811
        uid = str(event.get_sender_id() or "")
        return uid in _STANDALONE_ADMINS or getattr(event, "role", "") == "admin"

# ---------- 自动去重（每 24h 用大模型清一遍重复记忆） ----------
# _store 的写入时去重只看新写入 vs 近 300 条；措辞漂移、跨时间重复、
# 历史抽取失误要靠这个周期任务清。superseded_by 软删，与现有机制一致。
DEDUP_INTERVAL = 86400          # 24h
DEDUP_FIRST_DELAY = 7200        # 启动后先等 2h，避免重启就烧 token
DEDUP_MAX_FACTS = 400           # 单次最多参与判重的 live 条数（旧的往后排）
DEDUP_SIM = 0.55                # 文本预筛阈值，低于此不送大模型
DEDUP_EMB_SIM = 0.90            # 向量预筛阈值

DATA_DIR = Path(os.environ.get("QQNTBOT_DATA", str(ROOT / "data")))
DB_PATH = DATA_DIR / "memory.db"
CONFIG_FILE = DATA_DIR / "ltm.json"
BOT_DB = Path(
    os.environ.get(
        "LTM_BOT_DB", str(ROOT / "apps" / "AstrBot" / "data" / "data_v4.db")
    )
)
CMD_CONFIG = Path(
    os.environ.get(
        "LTM_CMD_CONFIG", str(ROOT / "apps" / "AstrBot" / "data" / "cmd_config.json")
    )
)

# 两种"死"必须分开，否则「周五要玩 X」会显示成「已过期」，根本没法排查：
#   EXPIRED：按保质期到期（时间到了，事实本身失效）
#   EVICTED：被同一个槽位的条数上限挤掉（它是新的，只是位置不够）
EXPIRED = -1
EVICTED = -2

# 「在打排位」「在赶稿」这类进行中的事很快过时，一直占着注入位还带误导。
# 按 slot 设保质期（天），到期 superseded_by=EXPIRED 软删；
# 下一轮 purge 把它们从表里删掉，软删只是给注入过滤和人工核对留个窗口。
# 没列出的槽位永不过期；无 slot 的老条目（dashboard 手工插的）按 "_" 键算。
# 带 due（明确的未来日期）的条目不用这张表，见 _expire_once。
DEFAULT_EXPIRE_DAYS: dict[str, int] = {
    "activity": 3,      # 正在做的事，3 天就没参考价值了
    "habit": 45,        # 长期习惯，一个半月没再提起就该淡出
    "plan": 7,          # 说不清具体哪天、只说"过几天"的计划，一周兜底
    "_": 180,           # 无槽位的旧条目，半年兜底清一次
}

# 记忆分两类，注入时各占固定名额，避免「最近写了什么就只看到什么」：
#   profile：长期成立的事实（住哪、是谁、养了什么、喜欢什么）
#   event：有时效的事（在做什么、准备做什么、习惯）
PROFILE_SLOTS = {"name", "age", "location", "identity", "pet", "relation",
                 "like", "dislike"}
EVENT_SLOTS = {"habit", "activity", "plan"}

DEFAULT_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "scan_interval": 300,      # 多久醒一次攒群消息（秒）；醒来本身不调用模型
    "scan_budget": 3,          # 每轮最多几个人被送模型
    "user_cooldown": 1800,     # 同一个人两次提取的最小间隔（秒）
    "extract_cooldown": 900,   # 私聊回复触发的最小间隔（秒）
    "max_tokens": 300,
    "third_party_scan": True,  # 第三方模式下是否也扫群历史（会产生 API 费用）
    "expire_enabled": True,    # 自动清理已过期的记忆（软删，打标记）
    "expire_days": DEFAULT_EXPIRE_DAYS,  # slot -> 保质期天数；缺失槽位永不过期
    "purge_enabled": True,     # 软删标记过的过期记忆再物理删掉（写了归档，见 PURGE_LOG）
}

# 物理删除前的归档。软删只是打标记，行还留在表里；真删掉后就找不回来了，
# 所以删之前把整行追加到一个 JSONL，事后还能按 id 手工恢复。
PURGE_LOG = DATA_DIR / "ltm_purged.jsonl"

# 本地模式的兜底端点；正常情况由 cmd_config.json 的 provider 配置决定
FALLBACK_LLM = ("http://127.0.0.1:8080/v1", "sk-llm-7d41c9e2", "Grey-9B-Heretic")

EMB_BASE = os.environ.get("LTM_EMB_BASE", "http://127.0.0.1:8097/v1").rstrip("/")
EMB_MODEL = os.environ.get("LTM_EMB_MODEL", "bge-small-zh-v1.5")

RECALL_TOP_K = 8
RECALL_MIN_SCORE = 0.45     # 动态事件的相关性门槛；0.32 太松，闲聊几乎都能过
RECALL_PROFILE_POOL = 60    # profile 参与打分的条数（不看时间，老事实也要能召到）
RECALL_EVENT_DAYS = 14      # 动态事件只在这段时间内召回
MAX_INJECTED = 4
INJECT_PROFILE = 2          # 长期档案固定占 2 个位（住哪/是谁/养了什么）
INJECT_EVENT = 2            # 时效事件固定占 2 个位（在做什么/最近在忙什么）
INJECT_MAX_CHARS = 600      # 记忆块总长度上限（约 400 token，64K 上下文的 0.6%）
INJECT_LINE_CHARS = 60      # 单条记忆截断长度
MAX_FACT_CHARS = 120
MAX_FACTS_PER_USER = 300
MULTI_SLOT_CAP = 6          # 多值槽位（喜欢/讨厌/习惯/在做的事）每人每槽最多几条
MAX_CANDIDATES = 8          # 一次提取最多入库几条
EXTRACT_BATCH = 40          # 一次送给模型的消息上限
MIN_BATCH = 8               # 积压满这么多条可用消息才值得一次调用
MAX_WAIT = 1800             # 积压不足时，最多等这么久也照样调用一次（秒）

DEDUP_TEXT = 0.85           # 多值槽位：文本相似判重阈值
DEDUP_EMB = 0.88            # 多值槽位：向量判重阈值

# 单值槽位：一个 uid 每个槽只留一条 live 记忆，新值直接顶掉旧值
SINGLE_SLOTS = {"name", "age", "location", "identity", "pet", "relation"}
# 多值槽位：可以并存多条，靠相似度去重 + FIFO 上限
MULTI_SLOTS = {"like", "dislike", "habit", "activity", "plan"}
SLOT_WHITELIST = SINGLE_SLOTS | MULTI_SLOTS

# 这些槽位说的是「最近在干什么」，会过期，注入时必须带时间
TIMED_SLOTS = {"activity", "habit", "plan"}

# 模型把值写成这些词等于没记
USELESS_VALUES = {
    "你", "他", "她", "它", "你们", "他们", "她们", "这个", "那个", "这些",
    "那些", "什么", "怎么", "这样", "那样", "一下", "一点", "真的", "反正",
    "哈哈", "呵呵", "东西", "事情", "问题", "感觉", "自己", "对方", "人家",
    "本人", "一个人", "有点", "比较", "非常", "特别", "没", "没有", "不是",
    "不知道", "算了", "随便", "都行", "一样", "null", "none", "无",
}

# relation 的值必须能看出是什么关系，否则「那个群有俩人」也会被当成家人
RELATION_WORDS = (
    "妈", "爸", "爹", "娘", "哥", "姐", "弟", "妹", "对象", "女友", "男友",
    "老婆", "老公", "媳妇", "室友", "舍友", "朋友", "同事", "同学", "师父",
    "徒弟", "儿子", "女儿", "家人", "家里",
)

SLOT_TEMPLATES = {
    "name": "对方叫{value}",
    "age": "对方{value}岁",
    "location": "对方在{value}",
    "identity": "对方是{value}",
    "like": "对方喜欢{value}",
    "dislike": "对方不喜欢{value}",
    "habit": "对方经常{value}",
    "pet": "对方养了{value}",
    "relation": "对方的{value}",
    "activity": "对方{value}",
    "plan": "对方计划{value}",
}

EXTRACT_PROMPT = """你在帮一个 QQ 群聊机器人维护它对某位群友的长期记忆。先给出已经记住的内容，再给出这位群友最近说过的话。

【已记住】
{known}

【最近说的话】
{lines}

任务：只从「这位群友自己说的话」里找长期成立的事实，或对已有记忆的更新。

值得记（slot 必须配对，别把身份记成 activity）：
- identity：身份、职业、专业、学校 → 「大专学生」「铁路学校铁供专业」
- location：常住地、上学地 → 「在东北上学」「广东」
- pet：养的宠物 → 「猫叫阿灰」
- relation：家人、室友、对象 → 「妈妈开公司」
- like / dislike：长期喜好 → 「边狱巴士」「兽人周边」
- habit：反复出现的习惯，要从多句话看出来 → 「四到五天洗一次澡」
- activity：正在做、还会持续一阵的事 → 「在玩情景巴士」
- plan：说了具体时间的安排 → 「周五玩警觉小队」「明天有早六」，value 里必须保留那个时间词

一律不记：
- 一次性的事、临时状态（「今天好累」「刚才吃了面」），除非它是有日期的计划
- 别人的事、别人的评价、群里的互动（被谁扩列、被谁夸、跟谁搭话）
- 玩笑、接梗、复述、表情、口头禅
- 情绪和主观感受（「想约人」「好烦」「羡慕」）
- 已经记过且没有变化的内容

写法：
- value 用 6-15 字自然短语，不要重复词（不写「喜欢喜欢」「在在」）
- 不要把「对方」「他」「你」写进 value，直接写事实
- 同一件事只说一遍；两种说法只留信息量大的那种

输出 JSON 数组，每项 {"slot": "槽位", "value": "事实", "ref": 原话编号}：
[{"slot": "plan", "value": "周五玩警觉小队", "ref": 3}, {"slot": "identity", "value": "大专学生", "ref": 5}]
没有值得记的就输出 []。只输出 JSON，不要解释。"""

PROMPT_FILE = Path(os.environ.get("LTM_PROMPT", str(DATA_DIR / "ltm_prompt.txt")))

# (mtime, settings) / (mtime, (base, key, model)) — 配置文件改动后自动失效
_settings_cache: tuple[float, dict[str, Any]] | None = None
_llm_cache: tuple[float, tuple[str, str, str]] | None = None


def _resolve_llm() -> tuple[str, str, str]:
    """Resolve the chat endpoint of the provider AstrBot is currently using.

    Returns:
        Tuple of (api_base, api_key, model).
    """
    global _llm_cache
    try:
        mtime = CMD_CONFIG.stat().st_mtime
    except OSError:
        return FALLBACK_LLM
    if _llm_cache and _llm_cache[0] == mtime:
        return _llm_cache[1]

    try:
        cfg = json.loads(CMD_CONFIG.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, json.JSONDecodeError):
        return FALLBACK_LLM

    pid = str(
        cfg.get("agent_runner", {}).get("config", {}).get("model", {}).get("provider_id", "")
    )
    provider = next((p for p in cfg.get("provider", []) if p.get("id") == pid), None)
    if not provider:
        logger.warning(f"[ltm] 找不到 provider {pid!r}，用本地兜底端点")
        return FALLBACK_LLM

    source = next(
        (
            s
            for s in cfg.get("provider_sources", [])
            if s.get("id") == provider.get("provider_source_id")
        ),
        None,
    )
    if not source:
        return FALLBACK_LLM

    base = str(source.get("api_base") or "").rstrip("/")
    keys = source.get("key") or []
    key = source.get("api_key") or (keys[0] if keys else "")
    model = str(provider.get("model") or "")
    if not base or not key or not model:
        return FALLBACK_LLM

    resolved = (base, key, model)
    _llm_cache = (mtime, resolved)
    logger.info(f"[ltm] extract via provider={pid} model={model}")
    return resolved


def _looks_mojibake(text: str) -> bool:
    """Detect UTF-8 text that was decoded as Latin-1 and re-saved.

    Args:
        text: Prompt text read from disk.

    Returns:
        True when the text looks like double-encoded Chinese.
    """
    latin = sum(1 for ch in text if "\x80" <= ch <= "\xff")
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return latin > 10 and cjk < latin * 0.2


def _demojibake(text: str) -> str | None:
    """Try to undo a Latin-1/CP1252 mis-decode.

    Args:
        text: Suspect text.

    Returns:
        Recovered text when it decodes back to valid UTF-8 Chinese, else None.
    """
    for enc in ("latin-1", "cp1252"):
        try:
            fixed = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if sum(1 for ch in fixed if "\u4e00" <= ch <= "\u9fff") > 5:
            return fixed
    return None


def load_settings() -> dict[str, Any]:
    """Return merged settings, re-reading ltm.json only when it changed.

    Returns:
        Settings dict with defaults filled in.
    """
    global _settings_cache
    try:
        mtime = CONFIG_FILE.stat().st_mtime
    except OSError:
        return dict(DEFAULT_SETTINGS)
    if _settings_cache and _settings_cache[0] == mtime:
        return _settings_cache[1]
    try:
        raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("ltm.json 必须是对象")
        merged = {**DEFAULT_SETTINGS, **raw}
        _settings_cache = (mtime, merged)
        return merged
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.warning(f"[ltm] ltm.json 读取失败，用默认值: {exc}")
        return dict(DEFAULT_SETTINGS)


def load_prompt() -> str:
    """Return the extraction prompt, preferring the editable file.

    The v4 prompt needs both ``{lines}`` (the messages) and ``{known}`` (the
    slot summary). Older files with only ``{lines}`` are still accepted; the
    missing ``{known}`` degrades to "no known facts shown".

    Returns:
        Prompt template.
    """
    try:
        text = PROMPT_FILE.read_text(encoding="utf-8")
    except OSError:
        return EXTRACT_PROMPT

    def ok(tpl: str) -> bool:
        return "{lines}" in tpl

    if _looks_mojibake(text):
        fixed = _demojibake(text)
        if fixed and ok(fixed):
            logger.warning("[ltm] ltm_prompt.txt 是乱码，已自动还原（建议检查文件编码）")
            text = fixed
        else:
            logger.warning("[ltm] ltm_prompt.txt 是乱码且无法还原，回落到内置提示词")
            return EXTRACT_PROMPT

    if ok(text):
        return text
    logger.warning("[ltm] ltm_prompt.txt 缺少 {lines} 占位符，回落到内置提示词")
    return EXTRACT_PROMPT


def _cosine(a: list[float], b: list[float]) -> float:
    """Return cosine similarity of two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _archive_purged(rows: list[tuple]) -> None:
    """Append hard-deleted facts to ``PURGE_LOG`` so they can be restored.

    Best effort: an unwritable archive must not block the cleanup, so failures
    are logged and swallowed.  Each line is one JSON object; ``deleted_at``
    keeps the file self-describing when read months later.

    Args:
        rows: ``(id, uid, text, value, slot, created, superseded_by, source)``.
    """
    keys = ("id", "uid", "text", "value", "slot", "created", "superseded_by", "source")
    now = time.time()
    try:
        with PURGE_LOG.open("a", encoding="utf-8") as fp:
            for row in rows:
                rec = dict(zip(keys, row))
                rec["deleted_at"] = now
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning(f"[ltm] purge archive failed: {exc}")


class Main(star.Star):
    """AstrBot plugin that gives the QQ bot long-term memory."""

    def __init__(self, context: star.Context) -> None:
        self.context = context
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._last_extract: dict[str, float] = {}
        self._last_scan_user: dict[str, float] = {}
        # 未被本轮预算处理到的消息留在这里，避免历史游标越过后永久丢失
        self._pending: dict[str, list[str]] = {}
        # 私聊里每个人最近说过的话，让一次单条回复也能带上上下文去抽取
        self._said: dict[str, list[str]] = {}
        self._init_db()
        self._scan_task: asyncio.Task | None = None
        self._dedup_task: asyncio.Task | None = None
        self._last_hist_id = self._max_history_id()
        logger.info(
            f"[ltm] memory db ready at {DB_PATH} (history cursor={self._last_hist_id})"
        )

    @staticmethod
    def _max_history_id() -> int:
        """Return the newest group-history row id, or 0 when unavailable."""
        if not BOT_DB.exists():
            return 0
        con = sqlite3.connect(f"file:{BOT_DB}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute("SELECT MAX(id) FROM platform_message_history").fetchone()
        except sqlite3.Error:
            return 0
        finally:
            con.close()
        return int(row[0] or 0) if row else 0

    # ---------- storage ----------

    def _conn(self) -> sqlite3.Connection:
        """Open a short-lived SQLite connection."""
        con = sqlite3.connect(DB_PATH, timeout=10)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def _init_db(self) -> None:
        """Create the facts table and add the newer columns when missing.

        ``dashboard`` also inserts into this table with only the four original
        columns, so every added column must be nullable or carry a default.
        """
        con = self._conn()
        try:
            con.execute(
                """CREATE TABLE IF NOT EXISTS facts (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       uid TEXT NOT NULL,
                       text TEXT NOT NULL,
                       emb TEXT,
                       created REAL NOT NULL,
                       used REAL,
                       hits INTEGER DEFAULT 0
                   )"""
            )
            existing = {
                row[1] for row in con.execute("PRAGMA table_info(facts)").fetchall()
            }
            for column, ddl in (
                ("slot", "ALTER TABLE facts ADD COLUMN slot TEXT"),
                ("value", "ALTER TABLE facts ADD COLUMN value TEXT"),
                ("source", "ALTER TABLE facts ADD COLUMN source TEXT DEFAULT 'chat'"),
                ("superseded_by", "ALTER TABLE facts ADD COLUMN superseded_by INTEGER"),
                ("conf", "ALTER TABLE facts ADD COLUMN conf REAL DEFAULT 1.0"),
                ("kind", "ALTER TABLE facts ADD COLUMN kind TEXT"),
                ("due", "ALTER TABLE facts ADD COLUMN due REAL"),
                ("pinned", "ALTER TABLE facts ADD COLUMN pinned INTEGER DEFAULT 0"),
            ):
                if column not in existing:
                    con.execute(ddl)
                    logger.info(f"[ltm] schema: added column {column}")
            # 老行没有 kind：按槽位回填一次，注入配额才能分层
            con.execute(
                "UPDATE facts SET kind = CASE "
                "WHEN slot IN ('name','age','location','identity','pet',"
                "'relation','like','dislike') THEN 'profile' "
                "WHEN due IS NOT NULL THEN 'plan' "
                "WHEN slot IN ('habit','activity','plan') THEN 'event' "
                "ELSE 'other' END WHERE kind IS NULL"
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_facts_uid ON facts(uid)")
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_live "
                "ON facts(uid, superseded_by)"
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_kind "
                "ON facts(uid, kind, superseded_by)"
            )
            con.commit()
        finally:
            con.close()

    # ---------- llm / embedding helpers ----------

    async def _embed(self, texts: list[str]) -> list[list[float]] | None:
        """Embed texts with the local NPU service; returns None when unavailable."""
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(
                    f"{EMB_BASE}/embeddings",
                    json={"model": EMB_MODEL, "input": texts},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                return [item["embedding"] for item in data]
        except Exception as exc:  # noqa: BLE001 - degrade to keyword-free recall
            logger.warning(f"[ltm] embedding unavailable: {exc}")
            return None

    async def _chat(self, prompt: str, max_tokens: int | None = None) -> str:
        """Run one short completion against the active provider.

        Reasoning models spend the whole token budget on reasoning and return
        an empty ``content`` when ``max_tokens`` is small, so reasoning is
        explicitly disabled.
        """
        base, key, model = _resolve_llm()
        # 本地端点推理免费、通常也不返回 usage：额度闸与记账只针对第三方。
        is_cloud = not any(h in base for h in ("127.0.0.1", "localhost", "10.0.", "192.168."))
        if is_cloud and not _quota_ok():
            raise RuntimeError("ltm 今日直连额度已满，跳过本轮抽取")
        limit = max_tokens or int(load_settings().get("max_tokens") or 300)
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": limit,
            "temperature": 0.2,
            "thinking": {"type": "disabled"},
        }
        async with httpx.AsyncClient(timeout=90) as client:
            resp = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
            )
            if resp.status_code in (400, 422):
                # 有些后端不认 thinking 参数，去掉再试一次
                payload.pop("thinking", None)
                resp = await client.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
                )
            resp.raise_for_status()
            payload_resp = resp.json()
            if is_cloud:
                _add_usage(int((payload_resp.get("usage") or {}).get("total_tokens") or 0))
            return payload_resp["choices"][0]["message"]["content"] or ""

    # ---------- recall ----------

    def _recent_rows(self, uid: str, limit: int) -> list[tuple[str, str | None, float]]:
        """Return the newest live facts as ``(text, slot, created)``."""
        con = self._conn()
        try:
            return con.execute(
                "SELECT text, slot, created FROM facts "
                "WHERE uid = ? AND superseded_by IS NULL "
                "ORDER BY created DESC LIMIT ?",
                (uid, limit),
            ).fetchall()
        finally:
            con.close()

    @staticmethod
    def _age_tag(created: float, now: float) -> str:
        """Describe how old a memory is, in the unit people actually use."""
        days = max(0.0, (now - created) / 86400)
        if days < 1:
            return "今天"
        if days < 2:
            return "昨天"
        if days < 7:
            return f"{int(days)}天前"
        if days < 40:
            return f"{int(days // 7)}周前"
        return f"{int(days // 30)}个月前"

    def _timed(
        self, text: str, slot: str | None, created: float, now: float, due: float | None = None
    ) -> str:
        """Stamp the memories whose meaning depends on when it was said.

        A plan carries its real date (「周五 11-28」) instead of 「今天」 ——
        otherwise the bot reads a two-day-old plan as something happening now.
        """
        if due:
            return f"{text}（{datetime.fromtimestamp(due).strftime('%m-%d')}）"
        if slot in TIMED_SLOTS:
            return f"{text}（{self._age_tag(created, now)}）"
        return text

    def _recent(self, uid: str, limit: int) -> list[str]:
        """Return the most recently stored live facts, time-stamped."""
        now = time.time()
        return [self._timed(t, s, c, now) for t, s, c in self._recent_rows(uid, limit)]

    async def _recall(self, uid: str, query: str) -> list[dict[str, Any]]:
        """Pick what this turn should see, quota-split between profile/event.

        Returning "the newest four" is why long-term memory felt useless: a
        fact stored months ago never surfaced, while one-off activities
        crowded out 「住哪」「养了什么」. Profile and event now hold separate
        quotas, and profile rows are never filtered out by age.
        """
        now = time.time()
        con = self._conn()
        try:
            rows = con.execute(
                "SELECT id, text, emb, created, slot, kind, due, "
                "COALESCE(pinned, 0) FROM facts "
                "WHERE uid = ? AND superseded_by IS NULL "
                "ORDER BY created DESC, id DESC LIMIT 400",
                (uid,),
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return []

        q = (query or "").strip()
        vectors = await self._embed([q]) if q else []
        qv = vectors[0] if vectors else None

        scored: list[dict[str, Any]] = []
        for fid, text, emb, created, slot, kind, due, pinned in rows:
            kind = kind or self._kind_of(slot or "", due)
            if kind == "event" and now - created > RECALL_EVENT_DAYS * 86400:
                continue
            score = 0.0
            if qv and emb:
                try:
                    fv = json.loads(emb)
                except json.JSONDecodeError:
                    fv = None
                if fv:
                    score = _cosine(qv, fv)
            scored.append(
                {
                    "id": fid,
                    "text": text,
                    "slot": slot,
                    "kind": kind,
                    "created": created,
                    "due": due,
                    "pinned": pinned,
                    "score": score,
                }
            )

        def take(
            pool: list[dict[str, Any]], limit: int, min_score: float, picked: list
        ) -> list[dict[str, Any]]:
            """Pick up to ``limit`` more, pinned first, then by score/date."""
            if limit <= 0:
                return []
            out: list[dict[str, Any]] = []
            pinned_rows = sorted(
                (m for m in pool if m["pinned"]), key=lambda m: m["created"], reverse=True
            )
            rest = sorted(
                (m for m in pool if not m["pinned"]),
                # 有明确日期的计划加一点权重，别被闲聊事件的向量分数挤掉
                key=lambda m: (m["score"] + (0.08 if m["due"] else 0), m["created"]),
                reverse=True,
            )
            for mem in pinned_rows + rest:
                if len(out) >= limit:
                    break
                if not mem["pinned"] and mem["score"] < min_score:
                    continue
                norm = self._norm(mem["text"])
                if any(self._similar(norm, self._norm(p["text"])) >= 0.85 for p in picked + out):
                    continue
                out.append(mem)
            return out

        profile_pool = [m for m in scored if m["kind"] in ("profile", "other")]
        event_pool = [m for m in scored if m["kind"] in ("event", "plan")]

        picked: list[dict[str, Any]] = []
        picked += take(profile_pool, INJECT_PROFILE, 0.0, picked)
        picked += take(event_pool, INJECT_EVENT, RECALL_MIN_SCORE, picked)
        # 一类不够时由另一类补位，保证至少不是空的
        if len(picked) < MAX_INJECTED:
            picked += take(event_pool, MAX_INJECTED - len(picked), 0.0, picked)
        if len(picked) < MAX_INJECTED:
            picked += take(profile_pool, MAX_INJECTED - len(picked), 0.0, picked)
        return picked[:MAX_INJECTED]

    # ---------- extraction ----------

    @staticmethod
    def _norm(text: str) -> str:
        """Lowercase and keep only CJK characters, latin letters and digits."""
        return re.sub(r"[^\u4e00-\u9fff0-9a-z]", "", (text or "").lower())

    @staticmethod
    def _similar(a: str, b: str) -> float:
        """Return a 0..1 similarity ratio between two normalised strings."""
        if not a or not b:
            return 0.0
        return difflib.SequenceMatcher(None, a, b).ratio()

    def _known_facts(self, uid: str) -> str:
        """Render the slot summary the model sees, so it stops re-extracting.

        Args:
            uid: Sender id.

        Returns:
            One ``slot: value、value`` per line, or a placeholder line.
        """
        con = self._conn()
        try:
            rows = con.execute(
                "SELECT slot, value, created FROM facts "
                "WHERE uid = ? AND superseded_by IS NULL AND value IS NOT NULL "
                "ORDER BY created DESC LIMIT 80",
                (uid,),
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return "（还没有任何记忆）"
        per_slot: dict[str, list[str]] = {}
        for slot, value, _created in rows:
            bucket = per_slot.setdefault(slot or "misc", [])
            if value not in bucket and len(bucket) < 4:
                bucket.append(value)
        lines = []
        for slot in sorted(per_slot):
            lines.append(f"{slot}: {'、'.join(per_slot[slot])}")
        return "\n".join(lines)

    @staticmethod
    def _worth_sending(text: str) -> bool:
        """Return True when a message may carry a first-person fact.

        This is only a coarse filter that saves prompt tokens: instructions,
        pure emoji and pure questions never reach the model.

        Args:
            text: One raw message.

        Returns:
            Whether the message is worth model tokens.
        """
        t = (text or "").strip()
        if len(t) < 2:
            return False
        if t[0] in "/#!！":
            return False
        # 纯表情、纯符号
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t):
            return False
        if re.fullmatch(r"\[[^\]]{1,10}\]", t):
            return False
        # 问句问的是别人，不是自己的事实
        if t.rstrip("。.!！~～ 　").endswith(("吗", "呢", "嘛", "?", "？")):
            return False
        return True

    def _parse_facts(self, raw: str, n_lines: int) -> list[tuple[str, str]]:
        """Parse the model's JSON array into validated ``(slot, value)`` pairs.

        Tolerates `````json`` fences and stray prose around the array.

        Args:
            raw: Raw model output.
            n_lines: How many messages were sent (used to sanity-check ``ref``).

        Returns:
            Accepted pairs, in model order.
        """
        m = re.search(r"\[.*\]", raw or "", re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            logger.info("[ltm] model output is not valid JSON, dropped")
            return []
        if not isinstance(data, list):
            return []

        out: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for item in data:
            if not isinstance(item, dict):
                continue
            slot = str(item.get("slot", "")).strip().lower()
            value = str(item.get("value", "")).strip().strip("`\"'“”‘’。，、；,.!！?？~～ 　")
            if slot not in SLOT_WHITELIST:
                continue
            if not 1 <= len(value) <= 24:
                continue
            if value.lower() in USELESS_VALUES:
                continue
            if slot == "relation" and not any(w in value for w in RELATION_WORDS):
                continue
            ref = item.get("ref")
            if isinstance(ref, int) and not 1 <= ref <= max(1, n_lines):
                # 编号越界说明模型在编，这条不要
                logger.info(f"[ltm] drop out-of-range ref {ref} for {slot}={value!r}")
                continue
            key = (slot, self._norm(value))
            if key in seen:
                continue
            seen.add(key)
            out.append((slot, value))
            if len(out) >= MAX_CANDIDATES:
                break
        return out

    @staticmethod
    def _render(slot: str, value: str) -> str:
        """Turn a ``(slot, value)`` into one natural Chinese sentence."""
        v = (value or "").strip()
        if slot == "pet" and not re.search(r"[只条个匹头]", v):
            v = f"只{v}" if len(v) <= 6 else v
        return SLOT_TEMPLATES.get(slot, "{value}").format(value=v)

    @staticmethod
    def _clean_value(value: str) -> str:
        """Normalise a value the model copied verbatim.

        The extractor likes to keep the speaker's wording, which produced
        entries like 「喜欢喜欢土素款袜子」「在在东北上学」「经常经常…」.
        Collapse a repeated 1-4 char prefix and strip filler punctuation.
        """
        v = re.sub(r"\s+", "", (value or "").strip()).strip("。，、；;,.!！?？~～")
        for _ in range(3):
            m = re.match(r"^(.{1,4}?)\1", v)
            if not m:
                break
            head = m.group(1)
            if len(v) - len(head) < 2:
                break
            v = v[len(head):]
        return v.strip("。，、；;,.!！?？~～")

    @staticmethod
    def _parse_due(value: str) -> float | None:
        """Turn 「周五/明天/5号」 into a concrete deadline, or None.

        A plan is not a 3-day activity: 「周五要玩警觉小队」 has to survive
        until Friday, otherwise the bot forgets it right when it matters.
        """
        now = datetime.now()
        text = value or ""

        def end_of_day(days: int) -> float:
            day = now + timedelta(days=days)
            return day.replace(hour=23, minute=59, second=0, microsecond=0).timestamp()

        m = re.search(r"大后天|后天|明天", text)
        if m:
            return end_of_day({"明天": 1, "后天": 2, "大后天": 3}[m.group(0)])

        week = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
        m = re.search(r"(下)?(?:周|星期|礼拜)([一二三四五六日天])", text)
        if m:
            target = week[m.group(2)]
            days = (target - now.weekday()) % 7
            if m.group(1):
                days += 7
            elif days == 0:
                days = 7  # 今天就是周五，说「周五」多半指下一个
            return end_of_day(days)

        m = re.search(r"(\d{1,2})\s*[号日]", text)
        if m:
            day = int(m.group(1))
            if 1 <= day <= 31:
                year, month = now.year, now.month
                try:
                    target = now.replace(day=day, hour=23, minute=59, second=0)
                    if target <= now:
                        month += 1
                        if month > 12:
                            month, year = 1, year + 1
                        target = target.replace(year=year, month=month)
                    return target.timestamp()
                except ValueError:
                    return None
        return None

    @staticmethod
    def _worth_storing(slot: str, value: str) -> bool:
        """Reject the obvious junk before it costs an embedding or a row.

        Everything here is free (regex only). The extraction prompt asks for
        the same things, but a 1.7B/9B model still slips one-offs through:
        「明天有早六」「被本地群0.5主动扩列」「想约人」.
        """
        v = (value or "").strip()
        if len(v) < 2 or len(v) > 30:
            return False
        if v in USELESS_VALUES:
            return False
        if re.fullmatch(r"[\W_]+", v):
            return False
        # 纯叠字/纯语气词（啊啊啊、哈哈哈）
        if re.fullmatch(r"(.)\1{1,}", v):
            return False
        # 一次性临时状态：没有"要/准备/约/打算"这类计划词就不算记忆
        if re.search(r"今天|昨天|刚才|刚刚|现在|马上|等会|一会儿|今晚|明天", v):
            if not re.search(r"要|准备|打算|计划|约|得|会", v):
                return False
        # 群内被动社交事件，对当事人没有长期价值
        if re.match(r"^(?:被|让|给).*(?:扩列|搭话|加好友|加了好友|表白|夸|@)", v):
            return False
        # 「想约人」「想吃面」这种没有对象的意向，一句话就过期
        if len(v) <= 4 and re.match(r"^(?:想|要|准备|打算|觉得|感觉|好像)", v):
            return False
        return True

    @staticmethod
    def _kind_of(slot: str, due: float | None) -> str:
        """Classify a fact for injection quotas."""
        if slot in PROFILE_SLOTS:
            return "profile"
        if due:
            return "plan"
        if slot in EVENT_SLOTS:
            return "event"
        return "other"

    async def _extract(self, uid: str, lines: list[str], source: str = "scan") -> None:
        """Send one batch to the model and persist what it finds.

        Args:
            uid: Sender id the facts belong to.
            lines: The user's own messages (a batch, oldest first).
            source: ``chat`` for a private-chat turn, ``scan`` for group history.
        """
        usable = [t for t in lines if self._worth_sending(t)]
        if not usable:
            return
        usable = usable[-EXTRACT_BATCH:]

        listing = "\n".join(f"{i}|{t}" for i, t in enumerate(usable, 1))
        prompt = load_prompt()
        if "{known}" in prompt:
            prompt = prompt.replace("{known}", self._known_facts(uid), 1)
        prompt = prompt.replace("{lines}", listing, 1)

        try:
            raw = await self._chat(prompt)
        except Exception as exc:  # noqa: BLE001 - skip this round, retry later
            logger.warning(f"[ltm] extract call failed ({source}): {exc}")
            return
        if not (raw or "").strip():
            logger.info(f"[ltm] empty model reply for {uid} ({source})")
            return

        tags = self._parse_facts(raw, len(usable))
        if not tags:
            logger.info(
                f"[ltm] nothing new for {uid} ({source}, {len(usable)} msgs, "
                f"{len(raw)} chars reply)"
            )
            return

        produced: list[tuple[str, str, str]] = []
        for slot, value in tags:
            text = self._render(slot, value)
            text = re.sub(r"\s+", "", text).strip("。，、；;,.!")
            if not 4 <= len(text) <= MAX_FACT_CHARS:
                continue
            produced.append((slot, value, text))
        if not produced:
            return

        await self._store(uid, produced, source)

    async def _store(
        self, uid: str, produced: list[tuple[str, str, str]], source: str
    ) -> None:
        """Persist facts with slot-keyed dedupe.

        Single-value slots keep one live row per slot: a new value supersedes
        the old one outright, which makes wording drift unable to pile up
        duplicates. Multi-value slots dedupe by normalised value, text
        similarity and embedding similarity, then cap per-slot rows FIFO.
        """
        # 入库前先清洗、过滤、同批合并：这些都不花 token，也省掉一次 embedding
        cleaned: list[tuple[str, str, str, float | None]] = []
        for slot, value, text in produced:
            value = self._clean_value(value)
            if not self._worth_storing(slot, value):
                continue
            text = re.sub(r"\s+", "", self._render(slot, value)).strip("。，、；;,.!")
            if not 4 <= len(text) <= MAX_FACT_CHARS:
                continue
            due = self._parse_due(value)
            nv = self._norm(value)
            merged = False
            # 同一轮里换着说法讲同一件事（课表两条、袜子两条），只留信息量大的
            for i, (eslot, evalue, etext, edue) in enumerate(cleaned):
                if eslot != slot or self._similar(nv, self._norm(evalue)) < 0.6:
                    continue
                merged = True
                if len(etext) < len(text):
                    cleaned[i] = (slot, value, text, due)
                break
            if not merged:
                cleaned.append((slot, value, text, due))
        if not cleaned:
            return

        texts = [text for _s, _v, text, _d in cleaned]
        vectors = await self._embed(texts) or []

        con = self._conn()
        added = 0
        try:
            existing = con.execute(
                "SELECT id, text, emb, slot, value, created, due, COALESCE(pinned, 0) "
                "FROM facts WHERE uid = ? AND superseded_by IS NULL "
                "ORDER BY created DESC, id DESC LIMIT 300",
                (uid,),
            ).fetchall()
            live = list(existing)
            # id -> [created, due, pinned]，FIFO 用它按真实先后决定淘汰谁
            meta = {r[0]: [r[5], r[6], r[7]] for r in existing}
            pre_existing = set(meta)
            now = time.time()

            for idx, (slot, value, text, due) in enumerate(cleaned):
                vec = vectors[idx] if idx < len(vectors) else []
                nv = self._norm(value)
                norm_text = self._norm(text)
                kind = self._kind_of(slot, due)
                dup = False
                stale: list[int] = []

                if slot in SINGLE_SLOTS:
                    for fid, old_text, _e, old_slot, old_value, _c, _d, _p in live:
                        if old_slot != slot:
                            continue
                        ov = self._norm(old_value or old_text)
                        if ov == nv or self._similar(ov, nv) >= 0.85:
                            dup = True
                            break
                        stale.append(fid)  # 同槽位旧值一律被新值顶掉
                else:
                    for fid, old_text, old_emb, old_slot, old_value, _c, _d, _p in live:
                        if old_slot != slot:
                            continue
                        ov = self._norm(old_value or "")
                        if ov and nv and (ov == nv or self._similar(ov, nv) >= DEDUP_TEXT):
                            dup = True
                            break
                        if self._similar(norm_text, self._norm(old_text)) >= DEDUP_TEXT:
                            dup = True
                            break
                        if vec and old_emb:
                            try:
                                ovec = json.loads(old_emb)
                            except json.JSONDecodeError:
                                ovec = None
                            if ovec and _cosine(vec, ovec) >= DEDUP_EMB:
                                dup = True
                                break

                if dup:
                    continue

                cur = con.execute(
                    "INSERT INTO facts "
                    "(uid, text, emb, created, slot, value, source, conf, kind, due) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        uid,
                        text,
                        json.dumps(vec) if vec else None,
                        now,
                        slot,
                        value,
                        source,
                        1.0,
                        kind,
                        due,
                    ),
                )
                new_id = cur.lastrowid
                for fid in stale:
                    con.execute(
                        "UPDATE facts SET superseded_by = ? "
                        "WHERE id = ? AND superseded_by IS NULL",
                        (new_id, fid),
                    )
                live.append(
                    (new_id, text, json.dumps(vec) if vec else None, slot, value, now, due, 0)
                )
                meta[new_id] = [now, due, 0]
                added += 1

            # 多值槽位超上限：淘汰最旧的，但
            #   ① 本轮刚写进来的不参与——同批 created 完全相同，按它排序会把
            #      「刚说的」当成最旧的挤掉（「周五要玩警觉小队」就是这么没的）
            #   ② pinned 和未来计划不淘汰
            #   ③ 标记 EVICTED，和"真的到期"分开，界面不再统一显示已过期
            counts: dict[str, list[int]] = {}
            for fid, _t, _e, old_slot, _v, _c, _d, _p in live:
                if old_slot in MULTI_SLOTS:
                    counts.setdefault(old_slot, []).append(fid)
            for slot_ids in counts.values():
                overflow = len(slot_ids) - MULTI_SLOT_CAP
                if overflow <= 0:
                    continue
                cand = [fid for fid in slot_ids if fid in pre_existing]
                cand.sort(key=lambda fid: (meta[fid][0], fid))
                for fid in cand:
                    if overflow <= 0:
                        break
                    _created, due, pinned = meta[fid]
                    if pinned or (due and due > now):
                        continue
                    con.execute(
                        "UPDATE facts SET superseded_by = ? WHERE id = ?",
                        (EVICTED, fid),
                    )
                    overflow -= 1
                    logger.info(
                        f"[ltm] evicted fact {fid} (slot cap {MULTI_SLOT_CAP})"
                    )

            con.execute(
                """DELETE FROM facts WHERE uid = ? AND id NOT IN (
                       SELECT id FROM facts WHERE uid = ? ORDER BY created DESC LIMIT ?)""",
                (uid, uid, MAX_FACTS_PER_USER),
            )
            con.commit()
            if added:
                logger.info(f"[ltm] stored {added} new fact(s) for {uid} ({source})")
        finally:
            con.close()

    # ---------- hooks ----------

    @filter.on_llm_request(priority=1)
    async def inject_memory(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """Append relevant memories to the system prompt.

        Runs before the judge's timeline block (priority 1 vs its -1/0) so the
        memory block stays background and the recent conversation remains the
        last thing the model reads. Every line names its owner: without that
        the bot read 「对方养了只猫叫阿灰」 as its own biography and answered
        questions about other people with the speaker's life.
        """
        uid = str(event.get_sender_id() or event.get_session_id() or "")
        if not uid:
            return
        query = (event.message_str or "").strip()
        memories = await self._recall(uid, query)
        if not memories:
            return

        now = time.time()
        try:
            who_name = str(event.get_sender_name() or "").strip()
        except Exception:  # noqa: BLE001 - 昵称拿不到也不影响注入
            who_name = ""
        who = f"{who_name}({uid})" if who_name else uid

        lines: list[str] = []
        budget = INJECT_MAX_CHARS
        used_ids: list[int] = []
        for mem in memories:
            label = self._for_prompt(mem["text"])
            label = self._timed(label, mem["slot"], mem["created"], now, mem["due"])
            line = (
                label
                if len(label) <= INJECT_LINE_CHARS
                else label[:INJECT_LINE_CHARS] + "…"
            )
            if budget - len(line) < 0:
                break
            if any(line in existing or existing in line for existing in lines):
                continue
            lines.append(line)
            used_ids.append(int(mem["id"]))
            budget -= len(line) + 2
        if not lines:
            return

        block = "\n".join(lines)
        req.system_prompt = (req.system_prompt or "").rstrip() + (
            f"\n\n[关于「{who}」的长期记忆 —— 这些是 TA 自己的事，不是你的经历；"
            f"里面提到的「阿灰」才是你。只当背景，不要逐条复述；"
            f"如果 TA 在问别人的事，别拿这些套到别人身上]\n{block}"
        )
        self._bump_hits(used_ids)
        logger.info(
            f"[ltm] inject {len(lines)}/{len(memories)} mem(s) for {uid} "
            f"({sum(len(x) for x in lines)} chars)"
        )

    @staticmethod
    def _for_prompt(text: str) -> str:
        """Render a stored fact for the prompt.

        Stored rows all start with 「对方」; in a prompt that already names the
        owner, repeating it only costs tokens and adds ambiguity.
        """
        return re.sub(r"^对方(?:的)?", "", (text or "").strip())

    def _bump_hits(self, ids: list[int]) -> None:
        """Record that these memories were actually shown to the model."""
        if not ids:
            return
        con = self._conn()
        try:
            now = time.time()
            con.executemany(
                "UPDATE facts SET hits = COALESCE(hits, 0) + 1, used = ? WHERE id = ?",
                [(now, fid) for fid in ids],
            )
            con.commit()
        except sqlite3.Error as exc:
            logger.warning(f"[ltm] hit counter failed: {exc}")
        finally:
            con.close()

    def _append_said(self, uid: str, texts: list[str]) -> list[str]:
        """Record what one person just said and return the rolling window."""
        buf = self._said.setdefault(uid, [])
        buf.extend(t for t in texts if t and t.strip())
        if len(buf) > 24:
            del buf[:-24]
        return buf

    @filter.on_llm_response()
    async def learn_from_turn(
        self, event: AstrMessageEvent, response: LLMResponse
    ) -> None:
        """Schedule fact extraction for private chats only.

        Group messages are all captured by the background scanner (they are in
        ``platform_message_history``), so replying in a group never triggers
        an extra model call here. Private chats have no scanner, so a reply is
        the only chance to learn — throttled by ``extract_cooldown``.
        """
        uid = event.get_sender_id() or event.get_session_id()
        if not uid:
            return
        # 群聊一律交给扫描器攒批处理，回复不触发
        if event.get_group_id():
            return
        user_text = (event.message_str or "").strip()
        if len(user_text) < 4:
            return

        said = self._append_said(uid, [user_text])

        now = time.time()
        cooldown = float(load_settings().get("extract_cooldown") or 900)
        if now - self._last_extract.get(uid, 0.0) < cooldown:
            return
        self._last_extract[uid] = now

        asyncio.create_task(self._extract(uid, list(said), "chat"))

    # ---------- group-history scanning ----------

    def _new_group_rows(self) -> list[tuple[int, str, str]]:
        """Return new group messages as (row_id, sender_id, text).

        Skips the bot's own output and any non-group chat.
        """
        if not BOT_DB.exists():
            return []
        con = sqlite3.connect(f"file:{BOT_DB}?mode=ro", uri=True, timeout=5)
        try:
            rows = con.execute(
                "SELECT id, sender_id, user_id, content FROM platform_message_history "
                "WHERE id > ? ORDER BY id ASC LIMIT 300",
                (self._last_hist_id,),
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            con.close()

        out: list[tuple[int, str, str]] = []
        for rid, sender, umo, content in rows:
            if "GroupMessage" not in str(umo):
                continue
            try:
                data = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                continue
            if data.get("type") == "bot":
                continue
            parts = [
                str(part.get("text") or "")
                for part in data.get("message", [])
                if part.get("type") in ("text", "plain")
            ]
            text = " ".join(p for p in parts if p).strip()
            if text:
                out.append((int(rid), str(sender), text))
        return out

    @filter.on_astrbot_loaded()
    async def start_scanner(self) -> None:
        """Start the background group-history scanner."""
        if self._scan_task is None:
            self._scan_task = asyncio.create_task(self._scan_loop())
            logger.info("[ltm] group history scanner started")
        if self._dedup_task is None:
            self._dedup_task = asyncio.create_task(self._dedup_loop())
            logger.info("[ltm] memory dedup loop started")

    async def _dedup_loop(self) -> None:
        """Every 24h, expire stale memories and let an LLM merge duplicates."""
        await asyncio.sleep(DEDUP_FIRST_DELAY)
        while True:
            try:
                expired = await self._expire_once()
                if expired:
                    logger.info(f"[ltm] auto clean: {expired} memory(ies) expired/evicted")
                purged = await self._purge_expired()
                if purged:
                    logger.info(f"[ltm] auto purge: {purged} expired memory(ies) deleted")
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                logger.warning(f"[ltm] auto expire/purge failed: {exc}")
            try:
                stats = await self._dedup_once()
                if stats["superseded"]:
                    logger.info(f"[ltm] auto dedup: {stats}")
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                logger.warning(f"[ltm] auto dedup failed: {exc}")
            await asyncio.sleep(DEDUP_INTERVAL)

    async def _expire_once(self) -> int:
        """Soft-delete memories past their per-slot shelf life.

        Returns:
            Number of freshly expired rows.
        """
        conf = load_settings()
        if not conf.get("expire_enabled", True):
            return 0
        ttl_raw = conf.get("expire_days") or DEFAULT_EXPIRE_DAYS
        ttl: dict[str, float] = {}
        for key, days in ttl_raw.items():
            try:
                ttl[str(key)] = max(0.0, float(days))
            except (TypeError, ValueError):
                continue
        now = time.time()
        con = self._conn()
        try:
            rows = con.execute(
                "SELECT id, slot, created, due, COALESCE(pinned, 0) "
                "FROM facts WHERE superseded_by IS NULL"
            ).fetchall()
            stale: list[int] = []
            for fid, slot, created, due, pinned in rows:
                if pinned:
                    continue  # 手工置顶的条目不会被自动清理
                if due:
                    # 明确的未来计划：过了那一天再加一天才失效
                    if now > float(due) + 86400:
                        stale.append(fid)
                    continue
                key = str(slot) if slot else "_"
                days = ttl.get(key, 0)
                if days > 0 and now - created > days * 86400:
                    stale.append(fid)
            for fid in stale:
                con.execute(
                    "UPDATE facts SET superseded_by = ? WHERE id = ?", (EXPIRED, fid)
                )

            # 补汰：_store 故意不让同一批新写入互相挤掉，所以一个槽位可能
            # 暂时超出上限（最多超出一批的量）。这里从最旧的开始收敛，
            # 不碰过期行、置顶行和还没到期的计划。
            dead = set(stale)
            evicted = 0
            buckets: dict[str, list[tuple[float, int, float | None, int]]] = {}
            for fid, slot, created, due, pinned in rows:
                if fid in dead or slot not in MULTI_SLOTS:
                    continue
                buckets.setdefault(slot, []).append((created, fid, due, pinned))
            for items in buckets.values():
                overflow = len(items) - MULTI_SLOT_CAP
                if overflow <= 0:
                    continue
                items.sort()
                for _created, fid, due, pinned in items:
                    if overflow <= 0:
                        break
                    if pinned or (due and float(due) > now):
                        continue
                    con.execute(
                        "UPDATE facts SET superseded_by = ? WHERE id = ?",
                        (EVICTED, fid),
                    )
                    overflow -= 1
                    evicted += 1
            con.commit()
        finally:
            con.close()
        return len(stale) + evicted

    async def _purge_expired(self) -> int:
        """Hard-delete memories already flagged expired (``superseded_by = -1``).

        ``_expire_once`` only flips the marker, so dead rows pile up forever and
        keep showing as 「（已过期）」.  Rows are copied to ``PURGE_LOG`` as JSONL
        before deletion — the marker is reversible only up to this point, after
        which an id can still be restored from the archive by hand.

        Also sweeps merged rows whose target row no longer exists: they were
        already dead (superseded by a duplicate) and the purge above can strand
        them by deleting the row they point at.

        Returns:
            Number of rows actually removed from the table.
        """
        conf = load_settings()
        if not conf.get("purge_enabled", True):
            return 0
        con = self._conn()
        try:
            # 先归档再删，同一个连接同一事务，避免"删了没归档"
            dead = con.execute(
                "SELECT id, uid, text, value, slot, created, superseded_by, source "
                "FROM facts WHERE superseded_by IN (?, ?)",
                (EXPIRED, EVICTED),
            ).fetchall()
            if dead:
                _archive_purged(dead)
                con.executemany("DELETE FROM facts WHERE id = ?", [(r[0],) for r in dead])
            removed = len(dead)
            # 被合并的行指向的目标行可能刚被删掉；多轮清悬空指针，直到没有
            while True:
                cur = con.execute(
                    "DELETE FROM facts WHERE superseded_by > 0 "
                    "AND superseded_by NOT IN (SELECT id FROM facts)"
                )
                n = cur.rowcount or 0
                if n <= 0:
                    break
                removed += n
            con.commit()
        finally:
            con.close()
        return removed

    async def _dedup_once(self, limit: int = DEDUP_MAX_FACTS) -> dict:
        """Run one LLM-assisted dedup pass over live memories.

        Cheap prefilter (normalised text similarity / embedding cosine)
        clusters near-duplicate candidates per user, then the LLM decides
        which rows really describe the same fact; losers get superseded_by
        pointed at the newest row of their cluster (soft delete, consistent
        with _store).  Returns ``{"groups", "superseded"}`` counts.
    """
        con = self._conn()
        try:
            rows = con.execute(
                "SELECT id, uid, text, value, emb, created FROM facts "
                "WHERE superseded_by IS NULL "
                "ORDER BY uid ASC, created ASC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            con.close()
        if len(rows) < 2:
            return {"groups": 0, "superseded": 0}

        # ---- 廉价预筛：uid 内相似条目聚成候选组（简单并查集） ----
        parent = {r[0]: r[0] for r in rows}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        info: dict[int, tuple[str, list[float]]] = {}
        for rid, _uid, text, value, emb, _created in rows:
            vec: list[float] = []
            if emb:
                try:
                    vec = json.loads(emb)
                except json.JSONDecodeError:
                    vec = []
            info[rid] = (self._norm(value or text), vec)
        items = [r for r in rows if r[0] in info]
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                if a[1] != b[1]:
                    continue  # 不同 uid 不比
                na, va = info[a[0]]
                nb, vb = info[b[0]]
                same = na == nb or self._similar(na, nb) >= DEDUP_SIM
                if not same and va and vb:
                    same = _cosine(va, vb) >= DEDUP_EMB_SIM
                if same:
                    ra, rb = find(a[0]), find(b[0])
                    if ra != rb:
                        parent[ra] = rb

        clusters: dict[int, list[tuple]] = {}
        for r in items:
            clusters.setdefault(find(r[0]), []).append(r)
        cand = [c for c in clusters.values() if len(c) >= 2]
        if not cand:
            return {"groups": 0, "superseded": 0}

        # ---- 大模型判重：逐组问哪些行是同一件事 ----
        superseded = 0
        merged_groups = 0
        con = self._conn()
        try:
            for group in cand:
                lines = "\n".join(
                    f"{i}. {text}" for i, (_rid, _u, text, _v, _e, _c) in enumerate(group, 1)
                )
                prompt = (
                    "下面是同一个人的几条长期记忆，可能有的在说同一件事（只是措辞不同）。\n"
                    "找出「说的确实是同一件事」的条目组。不确定的不要算重复。\n"
                    "只输出 JSON 数组，如 [[2,5],[7,9,11]]，每个子数组是一组重复条目的行号；"
                    "没有重复输出 []。\n记忆：\n" + lines
                )
                try:
                    raw = await self._chat(prompt, max_tokens=200)
                    m = re.search(r"\[.*\]", raw, re.S)
                    data = json.loads(m.group(0)) if m else []
                except Exception as exc:  # noqa: BLE001 - 一组失败不拖垮整轮
                    logger.warning(f"[ltm] dedup llm failed: {exc}")
                    continue
                if not isinstance(data, list):
                    continue
                for idxs in data:
                    if not isinstance(idxs, list) or len(idxs) < 2:
                        continue
                    picked = []
                    for i in idxs:
                        if isinstance(i, int) and 1 <= i <= len(group):
                            picked.append(group[i - 1])
                    if len(picked) < 2:
                        continue
                    keep = max(picked, key=lambda r: r[5])  # created 最新
                    olds = [r for r in picked if r[0] != keep[0]]
                    for r in olds:
                        con.execute(
                            "UPDATE facts SET superseded_by = ? "
                            "WHERE id = ? AND superseded_by IS NULL",
                            (keep[0], r[0]),
                        )
                        superseded += 1
                    merged_groups += 1
            con.commit()
        finally:
            con.close()
        return {"groups": merged_groups, "superseded": superseded}

    async def _scan_loop(self) -> None:
        """Periodically accumulate group messages and extract in batches."""
        while True:
            conf = load_settings()
            interval = max(60, int(conf.get("scan_interval") or 300))
            await asyncio.sleep(interval)
            if not conf.get("enabled", True):
                continue
            try:
                await self._scan_once()
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                logger.warning(f"[ltm] scan failed: {exc}")

    def _is_third_party(self) -> bool:
        """Return True when the bot runs on the third-party API."""
        try:
            cfg = json.loads(CMD_CONFIG.read_text(encoding="utf-8-sig"))
            pid = str(
                cfg.get("agent_runner", {})
                .get("config", {})
                .get("model", {})
                .get("provider_id", "")
            )
            if pid:
                return "deepseek" in pid
        except Exception:  # noqa: BLE001
            pass
        state = DATA_DIR / "api_mode.json"
        if not state.exists():
            return False
        try:
            return json.loads(state.read_text(encoding="utf-8")).get("mode") == "third_party"
        except Exception:  # noqa: BLE001
            return False

    async def _scan_once(self) -> None:
        """Queue new group messages per sender and extract full batches only.

        Waking up is cheap (no model call). A person goes to the model only
        when ``MIN_BATCH`` usable messages piled up, or when pending messages
        have waited longer than ``MAX_WAIT`` — one call then digests
        everything that person said since the last extraction.
        """
        conf = load_settings()
        if self._is_third_party() and not conf.get("third_party_scan", True):
            logger.info("[ltm] third-party mode: memory scan disabled by config")
            return

        rows = self._new_group_rows()
        if rows:
            self._last_hist_id = rows[-1][0]
            for _rid, uid, text in rows:
                buf = self._pending.setdefault(uid, [])
                buf.append(text)
                # 每人只留最近 60 条，控制内存
                if len(buf) > 60:
                    del buf[:-60]

        if not self._pending:
            return

        budget = max(1, int(conf.get("scan_budget") or 3))
        cooldown = float(conf.get("user_cooldown") or 1800)
        now = time.time()
        picked: list[tuple[int, str, list[str]]] = []
        for uid, texts in self._pending.items():
            usable = [t for t in texts if self._worth_sending(t)]
            if not usable:
                self._pending[uid] = []
                continue
            if now - self._last_scan_user.get(uid, 0.0) < cooldown:
                continue  # 冷却中，保留 pending 等下一轮
            last = self._last_scan_user.get(uid, 0.0)
            waited = now - last
            if len(usable) >= MIN_BATCH or waited >= MAX_WAIT:
                picked.append((len(usable), uid, usable))

        picked.sort(key=lambda item: -item[0])

        handled = 0
        for _score, uid, usable in picked:
            if budget <= 0:
                break
            budget -= 1
            handled += 1
            self._last_scan_user[uid] = now
            batch = usable[:EXTRACT_BATCH]
            self._pending[uid] = usable[EXTRACT_BATCH:]
            await self._extract(uid, batch, "scan")

        for uid in [k for k, v in self._pending.items() if not v]:
            self._pending.pop(uid, None)
        backlog = sum(len(v) for v in self._pending.values())
        logger.info(
            f"[ltm] scanned {len(rows)} msgs, {handled} sender(s) extracted, "
            f"{backlog} msg(s) queued"
        )

    # ---------- commands ----------

    @filter.command("记忆")
    async def show_memory(self, event: AstrMessageEvent, arg: str = "") -> None:
        """List what the bot remembers about the sender; ``去重`` runs dedup."""
        if arg == "去重":
            if not _is_admin(event):
                yield event.plain_result("这个指令只有管理员能用喵。")
                return
            yield event.plain_result("开始全库记忆去重（大模型判重），跑完汇报……")
            stats = await self._dedup_once()
            if stats["superseded"]:
                yield event.plain_result(
                    f"去重完成：合并 {stats['groups']} 组，压掉 {stats['superseded']} 条重复记忆。"
                )
            else:
                yield event.plain_result("去重完成：没发现重复的记忆。")
            return
        if arg == "清理":
            if not _is_admin(event):
                yield event.plain_result("这个指令只有管理员能用喵。")
                return
            expired = await self._expire_once()
            purged = await self._purge_expired()
            if expired or purged:
                yield event.plain_result(
                    f"清理完成：标记 {expired} 条（过期/被挤掉），"
                    f"并从库里删掉 {purged} 条（已归档到 ltm_purged.jsonl）。"
                )
            else:
                yield event.plain_result("清理完成：没有过期的记忆。")
            return
        uid = event.get_sender_id() or event.get_session_id()
        con = self._conn()
        try:
            rows = con.execute(
                "SELECT text, slot, created, superseded_by, due, "
                "COALESCE(pinned, 0) FROM facts "
                "WHERE uid = ? ORDER BY created DESC LIMIT 20",
                (uid,),
            ).fetchall()
        finally:
            con.close()
        if not rows:
            yield event.plain_result("我还没记住关于你的事。")
            return
        now = time.time()
        body = "\n".join(
            f"{i}. {self._timed(text, slot, created, now, due)}"
            + self._status_tag(superseded)
            + ("（置顶）" if pinned else "")
            for i, (text, slot, created, superseded, due, pinned) in enumerate(rows, 1)
        )
        yield event.plain_result(f"关于 {uid} 的记忆（共 {len(rows)} 条）：\n{body}")

    @staticmethod
    def _status_tag(superseded: int | None) -> str:
        """Explain *why* a row is dead — expiry and eviction are different."""
        if superseded == EXPIRED:
            return "（已过期）"
        if superseded == EVICTED:
            return "（被挤掉了）"
        if superseded:
            return "（已被更新取代）"
        return ""

    @filter.command("忘记")
    async def forget(self, event: AstrMessageEvent, keyword: str = "") -> None:
        """Delete memories matching a keyword, or all of them when empty."""
        uid = event.get_sender_id() or event.get_session_id()
        con = self._conn()
        try:
            if keyword:
                cur = con.execute(
                    "DELETE FROM facts WHERE uid = ? AND text LIKE ?",
                    (uid, f"%{keyword}%"),
                )
            else:
                cur = con.execute("DELETE FROM facts WHERE uid = ?", (uid,))
            con.commit()
            deleted = cur.rowcount
        finally:
            con.close()
        yield event.plain_result(f"忘掉了 {deleted} 条。")
