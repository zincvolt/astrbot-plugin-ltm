# astrbot-plugin-ltm

QQ 群聊的长期记忆插件，用于 [AstrBot](https://github.com/AstrBotDevs/AstrBot)。

它让机器人能"记住"跨会话的稳定事实：从对话里抽取值得记的内容，存成带向量的记忆；下次请求前按当前消息语义召回，注入 system prompt。设计取向是**宁可漏，不可错**——行为归纳（"这人喜欢被调侃"）不算事实，一律拒绝。

## 功能

- **分类抽取**：模型只输出 `slot|value|引用编号`，槽位限定 11 个。`kind` 分 `profile`（长期档案）/ `event`（有时效）/ `plan`（带日期）。
- **分层召回**：`profile` 不看时间、不设相似度门槛；`event` 限 14 天内且余弦 ≥ 0.45。注入时各占固定名额（2 + 2），避免「最近写了什么就只看到什么」。
- **入库前三道免费闸**：去重复词、丢一次性状态、同批相似合并——都在本地算，不花 token。
- **过期与淘汰分开**：`-1` = 保质期到，`-2` = 被同槽位上限挤掉（本身仍有效），`>0` 被新值取代。以前两者共用一个标记，导致「周五要玩 X」刚记上就显示"已过期"。
- **带归属注入**：块头写明「关于谁」，并声明「这是 TA 的事，不是你的经历」，防止模型把别人的事说成自己的。
- **后台扫描**：定时任务批量处理积压群消息，积压满 `MIN_BATCH` 条或等够 `MAX_WAIT` 才真正调模型一次。
- **第三方模型适配**：自动跟随 AstrBot 当前 provider（读 `cmd_config.json`），非本地模式不会去连已停掉的本地端口。
- **管理命令**：`/记忆` 查看，`/忘记 [关键词]` 删除；控制台可筛选、置顶、看已失效条目。

## 抽取算法

```
群/私聊原话 ──[1] 粗筛（纯规则，零成本）──> 积压批次
              ──[2] 模型抽取（JSON: slot/value/ref）──> 候选
              ──[3] 三道免费闸 ──> 入库（向量判重 + 单值槽顶替 + 多值槽 FIFO）
```

**第一级：粗筛（纯规则）**

剔掉 `/指令`、纯表情、纯标点、问句。像「南京这破班真上不动了」这种省略主语的口语**必须放行**——群聊里没人说「我喜欢 X」这种完整句，靠正则挖事实的命中率实测只有 0.6%。

**第二级：模型抽取**

把该人最近 ≤ 40 条消息编号送上，模型输出 JSON：`[{"slot": "activity", "value": "在南京上班", "ref": 12}]`。

槽位表（身份类不能记成 `activity`——这是最常见的错）：

| 槽位 | 单/多值 | 示例 |
|---|---|---|
| `name` / `age` / `location` / `identity` / `pet` / `relation` | 单值（新值顶掉旧值） | 我叫小灰 / 19 岁 / 南京 / 大专学生 / 一只仓鼠 / 室友阿明 |
| `like` / `dislike` / `habit` / `activity` / `plan` | 多值（相似去重 + 上限 6 条） | 喜欢打游戏 / 讨厌下雨 / 每天喝咖啡 / 在南京上班 / 周五玩警觉小队 |

**第三级：入库前三道免费闸**

1. `_clean_value` 去模型抄来的重复词（`喜欢喜欢` → `喜欢`、`在在` → `在`）
2. `_worth_storing` 丢一次性状态（`明天有早六`）、被动社交（`被谁扩列`）、无对象意向（`想约人`）
3. 同批相似度 ≥ 0.6 只留信息量大的那条（`周二周四各三节课` vs `每天 3.6 节课`）

**写入去重**

- 单值槽位（`name`/`age`/`location`/`identity`/`pet`/`relation`）：新值直接顶掉旧值
- 多值槽位：文本相似 ≥ 0.85 或向量 ≥ 0.88 视为重复；每槽每人最多 6 条
- 同槽位一个值是另一个的子串（`猫` / `猫咪`）→ 新说法入库，旧记录标 `superseded_by` 作废

**过期与淘汰**

| 标记 | 含义 | 触发 |
|---|---|---|
| `-1` | 已过期（事实本身时效到了） | `activity` 3 天 / `habit` 45 天 / `plan` 过 `due+1 天` |
| `-2` | 被挤掉了（仍然有效，只是没位置） | 同槽位超过 6 条，按 `(created, id)` 从旧到新淘汰 |
| `>0` | 已被更新或合并取代 | 单值槽顶替、子串去重 |

淘汰只处理**本轮之前就存在**的行，按真实时间顺序；`due > now` 的计划和 `pinned` 跳过。同批新写入不互相挤——否则同一秒写入的几条会随机互删。

**召回与注入**

- `profile`：最近 60 条参与打分，**不看时间也不设门槛**（150 天前的身份仍要能召到），取 2 条
- `event`：14 天内、余弦 ≥ 0.45（0.32 太松，闲聊几乎都能过），取 2 条
- 整块 ≤ 4 条、单条 60 字、总长 600 字（约 30–60 token）
- 每次注入写 `hits + 1` 和 `used`，日志打 `[ltm] inject N/M mem(s)`

## 提示词

内置在 `main.py` 的 `EXTRACT_PROMPT`，也可以放到 `<数据目录>/ltm_prompt.txt` 覆盖（按 mtime 热读，改完即生效，格式见 `ltm_prompt.example.txt`）。

文件必须含 `{known}`（已记住的）和 `{lines}`（最近说的话）两个占位符；缺占位符或编码损坏时自动回落到内置提示词。

## 配置

`<数据目录>/ltm.json`，缺省值：

```json
{
  "enabled": true,
  "scan_interval": 300,
  "scan_budget": 3,
  "user_cooldown": 1800,
  "extract_cooldown": 900,
  "max_tokens": 300,
  "third_party_scan": true,
  "expire_enabled": true,
  "purge_enabled": true
}
```

`scan_interval` 是多久醒一次攒消息（醒来本身不调模型）；`scan_budget` 是每轮最多几个人被送模型；`third_party_scan` 为 false 时非本地模式不扫群历史（不产生 API 费用）；`purge_enabled` 物理删除前会把整行归档到 `ltm_purged.jsonl`。

`expire_days` 可按槽位覆盖保质期（`slot -> 天数`），缺失的槽位永不过期。

## 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `QQNTBOT_ROOT` | 项目根目录 | 自动从 `__file__` 向上推断 |
| `QQNTBOT_DATA` | 数据目录（放 `memory.db`、`ltm.json`） | `<root>/data` |
| `LTM_BOT_DB` | AstrBot 的 `data_v4.db`（群历史来源） | `<root>/apps/AstrBot/data/data_v4.db` |
| `LTM_CMD_CONFIG` | AstrBot 的 `cmd_config.json`（读当前 provider） | `<root>/apps/AstrBot/data/cmd_config.json` |
| `LTM_PROMPT` | 提示词文件路径 | `<数据目录>/ltm_prompt.txt` |
| `LTM_EMB_BASE` | embedding 服务地址 | `http://127.0.0.1:8097/v1` |
| `LTM_EMB_MODEL` | embedding 模型名 | `bge-small-zh-v1.5` |

## 存储

SQLite `memory.db`，表 `facts`：`id, uid, text, emb, created, used, hits, slot, value, source, superseded_by, conf, kind, due, pinned`。

记忆库是运行数据，**不随代码发布**，运行时自建。首次启动会在旧库上自动补列，旧数据继续可用（`kind` 为空的按槽位归到 `profile`/`event`）。

## 依赖

- AstrBot 4.28+
- OpenAI 兼容的 embedding 服务（默认模型 `bge-small-zh-v1.5`，可用 `LTM_EMB_BASE` / `LTM_EMB_MODEL` 覆盖）
- 一个 OpenAI 兼容的 chat 服务用于抽取（自动读当前 provider）
- `httpx`

> 只调用外部 OpenAI 兼容接口，不负责部署模型本身。embedding 不可用时会退化成"取最近几条记忆"，不会报错。

## 许可证

AGPL-3.0-or-later，见 [LICENSE](LICENSE)。
