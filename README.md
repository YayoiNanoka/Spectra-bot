# Spectra-bot

一个接在 NapCat（OneBot v11）上的本地 QQ 聊天机器人。

写这个项目的初衷很简单：想做一个平时在群里安静潜水、聊到点子上才顺嘴接一句的群友型 Bot，而不是那种每句话都要 @ 触发、回复像客服模板的问答机。它会记住群里聊过的事和黑话、自己看图和发表情包、夜里整理日记，还带了一个本地 WebUI 面板和调试聊天室，改配置、翻记忆、排查它为什么插嘴（或闭嘴）都不用翻原始日志。

## 它平时会做什么

**读空气与防刷屏**
- 群友连发几条消息时会先防抖合并成一批再看，避免把一句拆成三段的话当成三次提问。
- 配上可选的 Jev 决策模型后，会自己判断当前要不要插话、以及这个问题值不值得切高推理深度；没配 Jev 时则回退到概率触发，照样能用。
- 回复支持分段发送和长度控制，频率太高会自动收着点；如果不小心在群里被禁言，会老老实实闭嘴，不会继续硬撞接口。

**看图与发表情包**
- 群里的普通照片、截图、梗图和动图（4×4 均匀抽帧）会按类型分开处理，擦边图也会做脱敏描述，尽量不把对话模型送进风控。
- 自带本地表情包库，支持同步 QQ 收藏或平时聊天顺手收图，聊到合适的时候自己挑一张发出去。

**长期记忆与人物印象**
- 一段话题聊完后，后台会抽离出原子记忆和群里的新黑话，下次聊到相关人或事时用向量检索翻出来。
- 每天凌晨会自动把当天的聊天整理成群画像和人物印象；私聊记忆与群聊记忆严格隔离，不会把私底下聊的事秃噜到群里。

**陪伴与日常小功能**
- 拍一拍互动（可以回拍，也可以顺带搭句话）、闲时给指定好友或主人发主动私聊、凌晨写当天日记并在早上把早报发给主人。
- 支持根据日记或当下心情改 QQ 个性签名，内置 9 家联网搜索引擎（Tavily、Bocha、Brave、Firecrawl、百度 AppBuilder、Exa、AnySearch、DeepSeek、SerpApi）按需查实时信息。
- 早报、主动私聊等和主人相关的互动走统一的 `owner_channel`，填好 `access.owner_qq` 就能收口管理。

**本地 WebUI 与调试聊天室**
- 启动后默认在 `http://127.0.0.1:6200` 打开本地控制台，可以直接改配置、切人设、管表情包、翻记忆库和日记、看实时日志，或者开 Dry-Run 静默跑测试（只走完整流程不往 QQ 真发）。
- 内置了一个仿 QQ 的三栏调试聊天室，消息里的原图和表情包会直接渲染出来，不同话题区间用浅色背景自然分开；点任意一条消息就能展开抽屉，看当时门控怎么判的、喂给模型的上下文长什么样、模型推了什么、调了哪些工具。
- 在配置里填上 NapCat 管理地址后，也能直接在页面里看 QQ 在线状态和扫码登录，不用来回切窗口。

## 快速开始

### 环境准备

- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/)
- 一个已经跑起来的 NapCat 实例（能连上 OneBot v11 反向 WebSocket）

### 1. 安装依赖并生成配置

```bash
uv sync
uv run spectra --init-config
```

`--init-config` 会在当前目录生成一份默认的 `config.json`（如果文件已经存在会拒绝覆盖；完整字段说明也可以直接看 [`config.example.json`](config.example.json)）。

### 2. 填最少 2~3 项就能跑

打开 `config.json`，先把最基本的几项填上：

1. **`llm`**：填一个 OpenAI 兼容的对话模型（`base_url`、`api_key`、`model`）。
2. **`napcat`**：在 NapCat 侧新建一个反向 WebSocket 客户端，指向 `ws://<host>:6199/ws`（如果你在 `napcat.access_token` 里设了令牌，两边填成一样的）。
3. **`access.owner_qq`**（推荐顺手填上）：填你自己的 QQ 号，早报推送、主动私聊和主人相关功能都会认这个号。

其他的（识图、向量记忆、Jev、搜索、表情包、日记开关等）都可以先不动，跑起来之后进 WebUI 慢慢调。如果只想先开网页改配置、暂时不连 NapCat，也可以运行：

```bash
uv run spectra --webui-only
```

### 3. 启动

```bash
uv run spectra --config config.json
# 需要更详细的终端日志时
uv run python -m spectra --config config.json --log-level DEBUG
```

启动后浏览器打开 `http://127.0.0.1:6200` 即可进入控制台。每个经过评估的消息批次还会顺手记一条结构化 Trace 到 `data/traces.jsonl`。

### 4. 改人设（热重载）

人设文件放在 `prompts/` 目录（路径可在 `session.prompts_dir` 改），改完直接生效，不用重启：

- `prompts/default.md`：全局默认人设
- `prompts/group_{群号}.md`：给某个群单独覆写人设
- `prompts/private_{QQ号}.md`：给某个私聊单独覆写人设

也可以直接在 WebUI 的「人格预设」页面里新建、编辑和切换。

## 主要配置项速览

| 配置节 | 必填 | 干嘛用的 |
| --- | --- | --- |
| `llm` | 必填 | 主对话模型（OpenAI 兼容 API），支持主模型/兜底模型、重试与工具调用上限。 |
| `napcat` | 必填 | 反向 WebSocket 监听地址（默认 `0.0.0.0:6199`）、分段回复、Dry-Run 静默开关、群禁言感知、心跳自动重连与 NapCat 管理地址（支持 WebUI 扫码登录）等。 |
| `access` | 推荐 | 主人 QQ（`owner_qq`）、管理员、忽略用户（默认忽略 Q 群管家）以及群聊/私聊黑白名单。 |
| `vision` | 可选 | 看图和表情包识别；不开可以把 `vision.enabled` 设为 `false`。 |
| `embedding` | 可选 | 向量嵌入模型，用于长期记忆与表情包语义检索；未填 `model` 时相关检索自动跳过（支持免 `api_key` 的本地 Ollama / vLLM 端点）。 |
| `jev` | 可选 | 轻量决策模型，负责读空气插话判断、思考深度路由、话题连续性和记忆重排；不配会自动回退。 |
| `web_search` | 可选 | 联网搜索开关和 9 家搜索源的 API Key，按需开启。 |
| `webui` | 可选 | 本地控制台配置，默认开启并仅监听 `127.0.0.1:6200`；如需外网访问建议配上 `auth_token`。 |

其余如 `gate`（防抖与发言密度）、`session`（话题切分）、`memory`、`stickers`、`poke`、`proactive`、`diary`、`signature` 等配置项均有开箱默认值，进 WebUI「系统设置」页可以对照中文说明逐项修改。

## 项目结构与本地开发

```text
spectra/
├── __main__.py          # CLI 入口（--init-config / --config / --webui-only）
├── bot.py               # 主调度循环，串联各模块
├── config.py            # Pydantic 配置模型与默认值定义
├── napcat.py            # NapCat OneBot v11 反向 WS 适配与发送控制
├── gate.py / jev.py     # 防抖、发言密度控制与 Jev 决策路由
├── llm.py / vision.py   # 对话模型、工具循环与图片/动图识别
├── memory.py            # 长期记忆、黑话检索、话题提炼（consolidation / profile_synthesis）
├── stickers.py          # 本地表情包库与选图发图
├── diary.py             # 凌晨写日记、早报推送与模糊印象注入
├── poke.py / proactive.py / signature.py / owner_channel.py
├── web_search.py        # 9 家联网搜索适配
└── webui.py + static/   # 本地 WebUI 服务与三栏调试聊天室前端
prompts/                 # 默认及分群/分私聊人设文件
docs/                    # 设计决策与需求记录
tests/                   # 单元测试与集成测试
```

本地改完代码可以跑一下格式检查、Lint 和测试：

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -v -W error::ResourceWarning
```

## 更多文档

- [模块设计与流程敲定记录](docs/decisions.md)
- [需求背景与调研记录](docs/requirements.md)
