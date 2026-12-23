<div align="center">

# LeapFlow：一切皆信号

[English](README.md) · **简体中文**

[![CI](https://github.com/modelscope/leapflow/actions/workflows/ci.yaml/badge.svg)](https://github.com/modelscope/leapflow/actions/workflows/ci.yaml)
[![PyPI](https://img.shields.io/pypi/v/leapflow?style=flat-square)](https://pypi.org/project/leapflow/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey?style=flat-square)](https://github.com/modelscope/leapflow)
[![DuckDB](https://img.shields.io/badge/DuckDB-OLAP-FFF000?style=flat-square&logo=duckdb&logoColor=black)](https://duckdb.org/)
[![MCP](https://img.shields.io/badge/MCP-Python_SDK-8B5CF6?style=flat-square&logo=python&logoColor=white)](https://github.com/modelcontextprotocol/python-sdk)
[![OpenAI](https://img.shields.io/badge/OpenAI-compatible-412991?style=flat-square&logo=openai&logoColor=white)](https://github.com/openai/openai-python)
[![prompt_toolkit](https://img.shields.io/badge/TUI-prompt__toolkit-1E8E3E?style=flat-square)](https://github.com/prompt-toolkit/python-prompt-toolkit)
[![Ed25519](https://img.shields.io/badge/Plugins-Ed25519_signed-4B5563?style=flat-square)](https://cryptography.io/)

[**演示**](#演示) · [**快速开始**](#快速开始) · [**架构**](#架构) · [**核心功能**](#核心功能) · [**学习与演化**](#学习与演化) · [**Physical AI**](#physical-ai) · [**参考**](#参考)

</div>

<div align="center">

🛰️ **统一信号空间** &nbsp;•&nbsp; 🦾 **Physical RSI** &nbsp;•&nbsp; 🧩 **插件协议**<br>
💻 **编码与办公智能体** &nbsp;•&nbsp; 🔌 **应用与 IM 桥接** &nbsp;•&nbsp; 🔁 **学习与演化**

</div>

LeapFlow 是**物理 RSI（recursive self-improvement，递归自我改进）基础设施**：虚拟信号（IM、操作系统事件、Web）与物理信号（机械臂、相机、仪器、IoT）进入同一条流水线，完成观察、上下文组装、决策与行动；每一次示范与执行结果都会作为证据回流，沉淀为可复用技能、蒸馏知识和受治理的能力升级。

同一套运行时同时充当桌面智能体，覆盖编码、办公与文档处理以及第三方应用（飞书、钉钉、Telegram、Slack）。由此，软件任务与物理任务共享同一执行循环、同一记忆与同一审批模型。

## 演示

**让通用 LLM 进入物理世界。** LeapFlow 将模型接入 Piper X 工作单元。模型根据相机观测和设备反馈规划动作，机械臂控制器负责执行。

### 从一句指令到实机行动

**任务类型：** 抓放任务（Pick-and-Place Task）<br>
**结果：** Piper X 夹起苹果、抬升，再放回桌面。

<sub>规划模型：<strong><em>DeepSeek-V4.1-Flash-1214</em></strong></sub>

<p align="center">
<a href="blogs/piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/apple.png"><img src="blogs/piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="苹果抓放：左侧是 Piper X 工作单元，右侧是 LeapFlow 终端界面"></picture></a>
</p>

[查看苹果抓放案例](blogs/leapflow-on-real-hardware.zh.md#demo-apple) · [观看录像](blogs/piper-x/videos/01-apple-pick-and-place.mp4)

### 从一次抓放到多步任务

**任务类型：** 长时程富接触任务（Long-Horizon Contact-Rich Task）<br>
**结果：** Piper X 在本子上写下「LEAP」。

<sub>规划模型：<strong><em>GPT-6.3-Astra</em></strong></sub>

<table align="center">
<tr>
<td align="center" valign="top"><a href="blogs/piper-x/videos/04-write-leap-readme.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/write-leap-result.jpg"><img src="blogs/piper-x/images/04-write-leap-preview.webp" width="384" alt="书写视频预览：Piper X 在本子上写下 LEAP"></picture></a></td>
<td align="center" valign="top"><a href="blogs/piper-x/images/write-leap-result.jpg"><img src="blogs/piper-x/images/write-leap-result.jpg" width="384" alt="本子上有蓝色墨水写成的 LEAP 四个字母，Piper X 夹着笔"></a></td>
</tr>
<tr>
<td align="center"><a href="blogs/piper-x/videos/04-write-leap-readme.mp4"><strong>书写过程</strong></a></td>
<td align="center"><strong>书写结果特写</strong></td>
</tr>
</table>

[查看纸面书写案例](blogs/leapflow-on-real-hardware.zh.md#demo-handwriting)

### 从一段示范到实机试跑

**任务类型：** 从示范中学习抓放（Pick-and-Place from a Demonstration）<br>
**结果：** Piper X 使用 [`pick-and-show-box` 技能草稿](blogs/leapflow-on-real-hardware.zh.md#demo-teach)抓起盒子并举高展示。该草稿由 LeapFlow 根据一段示范视频和文字目标生成。

<sub>技能学习模型：<strong><em>DeepSeek-V4.1-Flash-1214</em></strong></sub>

<table align="center">
<tr>
<td align="center" valign="top"><a href="blogs/piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/human-demo.png"><img src="blogs/piper-x/images/03a-human-box-demonstration-preview.webp" width="384" alt="抓取并展示盒子的示范视频"></picture></a></td>
<td align="center" valign="top"><a href="blogs/piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/robot-replay.png"><img src="blogs/piper-x/images/03b-robot-box-skill-execution-preview.webp" width="384" alt="盒子任务实机试跑时的 Piper X 工作单元"></picture></a></td>
</tr>
<tr>
<td align="center"><strong>示范视频</strong></td>
<td align="center"><strong>实机试跑</strong></td>
</tr>
</table>

[**查看 Piper X 的四个实机案例**](blogs/leapflow-on-real-hardware.zh.md) · [专用模型辅助抓放](blogs/leapflow-on-real-hardware.zh.md#demo-gum-box) <sub>（专用模型：<strong><em>Decision 3.0 Nano</em></strong>）</sub>

### 不止一台机械臂：设备接入与多节点组网

- **接入更多设备。** 通过兼容适配器，LeapFlow 可以读取相机和传感器的数据，也可以调用仪器及其他硬件支持的操作。
- **连接多个节点。** 设备既可接在本地，也可分布在多个边缘节点。LeapFlow 将[请求路由](#physical-ai)到设备所属节点。

## 动态

- **v0.13.0** — 持久化任务续接与有作用域的恢复，以及面向长周期软件与硬件任务的上下文管理改进
- **v0.12.0** — LeapBoard 实时任务监控，支持会话级硬件观察与共享相机预览

<details>
<summary>历史版本（v0.11.0 及以前）</summary>

- **v0.11.0** — 精简快速开始与硬件指南、新增架构图，并整合离线回归与 journey 测试
- **v0.10.0** — 面向硬件的学习与演化：把视频与轨迹学习转化为可审阅的技能草稿，依据证据细化技能，并为长周期硬件任务提供经验证的任务结果
- **v0.9.0** — 可选的 VLA 与决策模型专家：声明式模型服务、只读模型查询、会话级证据共享，以及带同意的服务生命周期管理
- **v0.8.3** — 可配置的工具调用预算与护栏，覆盖重复调用与长周期任务
- **v0.8.2** — 后端 RPC 可靠性、持久化监控投递，以及硬件流与设备集群恢复方面的改进
- **v0.8.1** — 仅报告的硬件观察策略，以及 profile 级 `leap hw stop`（会明确说明停机后果）
- **v0.8.0** — 面向节点本地硬件技能的批量运动规划与可插拔视图规划
- **v0.7.0** — LHP 硬件设备网络与集群生命周期、Piper 驱动、节点本地技能、LeapCalib、共享视觉、闭环执行，以及 Python 3.10 兼容
- **v0.6.0** — 基准资格验证套件（36 个场景、12 个外部集成）、受治理的硬件降级协调器、故障指纹、CUA 窗口目标契约与自适应上下文保留
- **v0.5.0** — LeapRobot：受治理的机器人控制、本地/远程 VLA 推理、实时伺服、遥操作与 episode 导出；hc.v1 描述符、机械臂与 ROS 2 传输
- **v0.4.0** — 渐进式工具披露、提示词前缀缓存、缓存命中遥测、技能策展器与调度器产品化
- **v0.3.0** — 事件溯源自演化流水线、`leap evolve` CLI，以及 LeapBoard 的演化视图与因果视图
- **v0.2.0** — Teacher/student 世界模型自演化、Hardware Context Protocol（hc.v0）、8 个通用硬件工具、LeapBoard 硬件透镜与设备预览流水线
- **v0.1.1** — DeepSeek Harness 插件兼容、受限 Node.js 桥接与组件感知的判定结论
- **v0.1.0** — 一等公民插件：自适应演化、插件市场（Ed25519 签名）、沙箱隔离与网关适配器
- **v0.0.9** — 实时信号流水线、TUI 思考过程展示、跨会话历史，以及长任务收敛加固
- **v0.0.8** — 跨平台 Windows 支持、带 cassette 回放的 journey 测试层与 CI
- **v0.0.7** — 百万级上下文窗口、自校准 token 估算器与并发 TUI 会话隔离

</details>

## 社区

<details>
<summary>加入微信群或钉钉群</summary>

<div align="center">

**扫码加入 LeapFlow 交流群**

<table align="center">
  <tr>
    <td align="center" width="240">
      <img src="assets/readme/leapflow-wechat-group-qr.png" width="160" alt="LeapFlow 微信交流群二维码"><br>
      <sub>微信群</sub>
    </td>
    <td align="center" width="240">
      <img src="assets/readme/leapflow-dingtalk-group-qr.png" width="160" alt="LeapFlow 钉钉交流群二维码"><br>
      <sub>钉钉群</sub>
    </td>
  </tr>
</table>

</div>

</details>

## 快速开始

**1. 安装** — 需要 Python 3.10 或更高版本：

```bash
pip install leapflow
```

<details>
<summary>从源码安装</summary>

```bash
git clone https://github.com/modelscope/leapflow.git
cd leapflow
uv sync --all-extras --no-extra leapspace
```

该开发环境包含除 LeapSpace 之外的可选依赖。基础安装即可启动 TUI。

</details>

**2. 配置模型** — 启动交互式 TUI：

```bash
leap
```

设置端点与可用模型，并替换其中的占位符：

```text
/config llm set --base-url https://api.openai.com/v1 --model YOUR_MODEL --api-key YOUR_API_KEY
```

凭据保存在本地密钥库中。

<details>
<summary>支持的端点与安全的 Shell 配置方式</summary>

基础安装同时包含两种传输层：OpenAI 兼容端点（OpenAI、DashScope、DeepSeek）与原生 Anthropic Messages；具体使用哪种格式由端点决定。

```bash
leap config llm set --base-url https://api.openai.com/v1 --model YOUR_MODEL
leap config llm key            # 交互式输入密钥，不落入 shell 历史
```

</details>

**3. 开始任务**

```bash
leap                          # 交互式 TUI
leap "summarize this repo"    # 一次性对话
```

<details>
<summary>恢复会话与切换运行模式</summary>

```bash
leap --resume SESSION_ID      # 从该会话最初的工作区恢复
```

TUI 默认使用共享的 `leapd` daemon。`--no-daemon` 请求进程内执行；`--mock-host` 使用模拟平台替代原生桌面执行，但仍需配置可用的模型。

</details>

<details>
<summary>macOS 上的原生桌面执行</summary>

截屏、辅助功能与输入注入使用原生后端：

```bash
brew install trycua/tap/cua-driver
leap host doctor
```

请授予所需的 macOS 隐私权限。编码工具与硬件集成各有自己的前置条件；模拟桌面不会模拟真实设备。

</details>

如果配置或启动遇到问题，请参阅[故障排查](#故障排查)。

## 架构

### 分层视图

[![从信号源经上下文、OODA、硬件到学习的分层 LeapFlow 架构](assets/readme/leapflow-system-architecture.en.svg)](assets/readme/leapflow-system-architecture.en.svg)

*分层架构：从信号源经上下文、OODA、硬件到学习。实线连接表示逐轮的观察/行动路径；虚线连接表示跨轮次的延迟学习与反馈。可打开图片查看完整细节。*

信号先经过采集与规范化、共享状态和上下文流水线，再由 **观察 → 定向 → 决策 → 行动（OODA）** 循环选择动作。动作结果作为观察回流。持续观察并不要求对每个采样都调用模型。

六类职责保持分离：信号源与规范化、状态与上下文、决策与恢复、动作与硬件、学习与演化、呈现与运维。认知与执行编排运行在同一个循环中；设备与节点访问始终留在受治理的硬件层。该图是职责地图，而非精确的调用顺序或时序保证。

**Physical RSI** 把执行、基于证据的学习与受治理的能力更新连接起来。技能、知识与因果记录让改进可复用、可检查；但有效性与自主性仍需在具体任务与设备上验证。

### 一切皆插件

多数扩展点遵循同一套插件契约，所有插件都由同一套机制完成发现、注入与释放。

<details>
<summary>插件扩展点</summary>

| 扩展类型 | 作用 |
|---|---|
| 工具与 IM 集成 | 智能体可执行的动作，以及平台桥接 |
| 推理提供方 | 同一对话接口背后的模型后端 |
| 被动与主动观察 | 环境信号与按需探测 |
| 设备传输与推理策略 | 物理协议与策略选择 |
| 视觉处理器 | 图像与视频理解 |

</details>

每个客户端持有自己的会话与工作区绑定。多个 TUI 可以共享同一 daemon/profile，而每个会话仍保留各自的对话与上下文状态。高频硬件控制留在拥有设备的节点上。

## 核心功能

### 编码与桌面

定位 → 读取 → 编辑 → 验证代码；后端配置完成后，还可执行原生桌面动作。先通过 `leap "summarize this repo"` 了解仓库，再提出有作用域的修改请求并加以验证。工具可用性可在 TUI 中通过 `/tool` 查看。

<details>
<summary>编码与桌面工具参考</summary>

| 工具 | 用途 |
|---|---|
| `repo_map` | 语言、结构与入口 |
| `code_search` / `code_intel` | 正则搜索与 Python 文档符号 |
| `edit_file` | 锚点替换或 unified diff；存在歧义的编辑会被拒绝 |
| `git_query` / `git_write` | 结构化的仓库操作 |
| `test_run` / `lint_check` | 检测并运行测试/静态检查套件 |
| `web_fetch` | 只读的页面/API 抓取 |
| `terminal_session` | 持久 Shell 会话，需显式启用 |

</details>

### 学习与演化

[![示范学习、执行反馈与能力演化，以及累积的知识与因果记录](assets/readme/leapflow-learn-evolve.en.svg)](assets/readme/leapflow-learn-evolve.en.svg)

*学习与演化路径总览。实线箭头表示主要处理流程；虚线箭头表示条件性要求与跨会话反馈。每条路径都有自己的触发条件与生命周期。*

<details>
<summary>学习与演化的阶段及产物</summary>

| 路径 | 四个阶段 | 输出 / 后续 |
|---|---|---|
| 示范学习 | 证据采集 → 理解/评估 → 能力对齐 → 草稿发布 | 保留的证据、新的 DRAFT 技能，或针对已有技能的修订提案 |
| 执行反馈 | 执行证据 → 会话收尾 → 回顾评估 → 知识/技能反馈 | 蒸馏知识与可审阅的修订；teacher 的采集假设仍需进一步验证 |
| 能力演化 | 基于证据的需求 → 实时能力解析 → 受治理的变更 → 效果验证 | 已安装能力足够时复用/no-op；可满足但尚未满足的需求可进入受治理的变更 |

</details>

技能、蒸馏知识、能力目录/信任与因果记录在这些路径中逐步累积。记录涵盖被拒绝与 no-op 的分支，用以解释某项能力为何改变、或为何没有改变。

**证据、建议与授权是三件独立的事。** 知识支持、授权与观测到的效果各有独立的判断依据。草稿、模型置信度分数、teacher 建议或环境变化，都不授予执行权限，也不构成审批豁免。

**从有限媒体中学习** — 提供本地文件或 HTTP(S) URL，并给出目标：

```text
/teach import ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

导入既不会启动实时记录器，也不会触发物理动作。视觉理解使用已配置的主多模态模型，证据与分析预算均有上限。是否发布取决于可学习性评估；未解决的问题可以保留证据而不产出草稿。复用前先审阅草稿。

<details>
<summary>CLI 导入、实时教学、技能审阅与评估</summary>

```bash
leap teach --from-video ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

已发布的草稿把可读的 `SKILL.md` 与摘要绑定的 `task.json` 配对，后者记录意图、角色、子任务、条件、引用与未满足的需求。能力对齐是建议性的；历史证据与已保存的草稿并不能证明当前的运动就绪。

**录制一次实时示范** — 桌面或单独配置的机器人教学：

```text
/teach start "open Safari and bookmark this page"
/annotate switch to reader view first
/teach stop
```

CLI 入口为 `leap teach "open Safari and bookmark this page"`。暂停、恢复、丢弃与噪声标记等控制项列在[进阶用法](#进阶用法)中。

**先审阅，再显式请求复用：**

```text
/skill
/skill show organize-inbox
/skill review
/skill approve SUGGESTION_ID
```

```bash
leap run --skill organize-inbox
```

新草稿与修订提案是两类不同的产物；只审批已经审阅过的建议。技能依靠观测到的成功逐步累积成熟度：`DRAFT → CANDIDATE → VERIFIED → PRODUCTION`。物理执行仍然保留预览、有作用域的审批、原生前置条件与不确定副作用防护。

**评估执行证据：**

```bash
leap evolve --session SESSION_ID --reason manual --wait
leap board evolution
```

daemon 为指定会话封装新的证据，并把 teacher 工作持久化排队。评分可以在能力提案关闭时运行。通过 `leap config set evolution.enabled true`（默认 `false`）显式启用提案；任务相关性、实时解析、策略、验证、审批与生命周期仍支配每一次变更。

</details>

任务进度区分“已提交的阶段”与“经验证的结果”。工具调用完成或运动执行完毕，并不证明整个任务成功；所要求的条件必须由新的测量或恰当的独立观察来支撑。

### Physical AI

#### 硬件协议与设备访问

[![YAML 设备描述、HCP 操作，以及由本地节点与算力节点组成的 LHP 网络](assets/readme/leapflow-hardware-stack.en.svg)](assets/readme/leapflow-hardware-stack.en.svg)

*设备描述与多节点组网。每个节点拥有一个设备组；本地部署即单节点情形。*

一个**节点**管理一组设备。HCP（Hardware Context Protocol）描述设备及其操作；LHP（LeapFlow Hardware Protocol）发现设备，并把请求路由到所属节点。

<details>
<summary>硬件访问组件与设备声明</summary>

| 组件 | 作用 | 范围 |
|---|---|---|
| HCP — Hardware Context Protocol | 统一的设备描述，以及读取、写入、探测与停机操作 | 描述与操作格式不依赖节点位置。 |
| LHP — LeapFlow Hardware Protocol | 主机—节点连接、设备发现、请求路由与状态聚合 | 本地部署为单节点情形；其他设备在拥有它们的节点上执行。 |
| 设备适配器 | 连接机器人协议、外部服务与厂商驱动 | 运行在拥有该设备的节点上，负责实际通信。 |

**节点**是拥有某个设备组的运行时；**设备网络（fabric）** 即 LHP 设备网络。YAML 描述身份、通道、安全范围与连接设置。已声明的设备在使用前会经过校验；操作在各处表现形式一致，但新的协议或厂商 SDK 仍需各自的集成与设备验证。

</details>

#### 多节点组网与设备操作流程

节点可以拥有异构的机械臂、相机、传感器与仪器。高频采样与伺服控制留在设备附近；与任务相关的派生观察进入后续决策。

“检查与审批”并不意味着只读检查或停机需要写入审批：涉及隐私的观察保留各自的同意要求，`hw_estop` 无需审批。写入操作继续受已声明的安全包络、有作用域的许可、租约与节点本地检查约束。

主机负责就目标进行推理；节点本地技能在设备附近规划与执行。对于会产生动作的技能，请按 **规划 → 审阅/审批其摘要 → 执行 → 检查状态与最新结果证据** 的流程推进。审批只作用于该计划；无关的运动不会被授权。

<details>
<summary>设备操作流程图与 TUI 请求示例</summary>

[![经过检查的任务请求转为 HCP 操作，经 LHP 路由到设备所有者，并回传观察与结果](assets/readme/leapflow-hardware-access.en.svg)](assets/readme/leapflow-hardware-access.en.svg)

*设备操作流程。本地与远程设备使用同一套操作模型；结果沿请求路径返回。*

任务请求 → 适用的状态/安全/审批检查 → HCP 操作 → 按设备身份进行 LHP 路由 → 拥有节点的检查 → 适配器/设备 → 统一的观察与结果。

TUI 请求示例：“为我的工作单元规划所选的运动技能。展示它的参数与摘要，请我审批这一确切的计划，然后执行并汇报状态与最新的结果证据。”

</details>

<details>
<summary>硬件工具与随附能力</summary>

| 分组 | 工具 | 边界 |
|---|---|---|
| 检查 | `hw_list` · `hw_describe` · `hw_read` · `hw_status` | 只读；适用时需隐私同意 |
| 动作 | `hw_configure` · `hw_actuate` · `hw_dispense` · `hw_batch_actuate` | 审批与设备安全 |
| 停机 | `hw_estop` | 无需审批；报告 `stop_effect` / `stop_verified` |
| 控制 | `hw_control_start` · `hw_control_stop` · `hw_control_status` | 租约式 deadman |
| 集群 | `hw_fleet_status` · `hw_fleet_discover` · `hw_fleet_reconnect` · `hw_fleet_halt_all` | 多节点健康、发现、恢复与停机 |
| 技能 | `hw_skill_list` · `hw_skill_run` · `hw_skill_status` · `hw_skill_stop` | 节点本地；产生动作的运行使用计划摘要审批 |
| 数据 | `hw_skill_label` | 为已录制的执行结果打标签 |

随附集成包括 Piper/Feetech 机械臂、RealSense 相机、ROS 2 传输、模型服务，以及用于标定、感知、抓取建议、运动序列与策略的节点技能。驱动 SDK 与可选依赖安装在拥有相应设备的节点上。

仅靠模型推理永远不会驱动设备。策略的使用始终位于节点本地技能之后，并需计划摘要审批；原生服务与物理资格验证是彼此独立的要求。Episode 录制/导出支持独立的离线训练工作流。

</details>

<details>
<summary>主机 + 节点部署（分布式设备的推荐方式）</summary>

在两端安装兼容的 LeapFlow 版本；先准备好节点的设备/工作单元声明与厂商驱动。

```bash
# 主机：生成许可签发密钥；只把其中的公钥 PEM 块交给节点。
leap hw permit-key

# 节点：设置私有共享 token 与主机的公钥文件。
export LEAPFLOW_LHP_TOKEN='YOUR_SHARED_TOKEN'
export LEAPFLOW_LHP_PERMIT_ISSUER_KEYS="$HOME/host-permit.pub.pem"
leap hw serve --node-id edge01 --host 0.0.0.0 --port 8767

# 主机：把集群指向该节点；使用同一个私有 token。
export EDGE_LHP_TOKEN='YOUR_SHARED_TOKEN'
export LEAPFLOW_FLEET_NODES='[{"node_id":"edge01","endpoint":"tcp://NODE_ADDRESS:8767","token_env":"EDGE_LHP_TOKEN"}]'
leap daemon restart
leap hw list
```

本地主机部署在本地加载适配器；节点也可以独立运行。网络 token 用于认证连接；签名许可与设备验证另行支配动作执行。

停止节点需要 **在该节点上、以同一用户/profile** 执行：

```bash
leap hw stop --node-id edge01
```

**停止服务不等于断电、驻停，也不等于已验证的物理安全。** 机械臂可能仍处于带电状态；断开后姿态、力矩与物品保持情况均未经验证。该节点的监控/deadman 与经该节点的远程干预将不可用。请保持硬件有人值守，并遵循其物理安全规程。

</details>

<details>
<summary>设备接入与标定</summary>

```bash
leap hw init my_sensor
leap hw validate my_sensor
leap hw probe my_sensor
leap hw verify my_sensor --as operator
```

未经验证或缺少停机能力的执行器保持只读。许可由 Ed25519 签名、绑定 nonce/TTL，并在节点上校验；信任通过观测到的成功逐步获得。本地停机始终无需审批，网络中断期间同样可用。

机械臂/相机标定请参阅 [LeapCalib 快速开始](src/leapcalib/README.md)。标定并不为每次抓取或每个策略背书；所需证据由所选操作本身负责。

</details>

### LeapBoard

面向会话分析、硬件与演化的实时看板，由服务端驱动。在 TUI 中输入 `/board` 即可打开。

<details>
<summary>看板命令与自定义视图</summary>

```text
/board hardware
/board finance
/board templates add ./custom.yaml
```

YAML 模板可以在不改动看板代码的前提下增加视图。外设发现、预览与设置沿用同一运行时的同意与写入路径。

</details>

### 网关

IM 集成（飞书、钉钉、Telegram、Slack）扩展了信号边界。入站事件经规范化、分类、过滤后被路由到相互隔离的聊天会话。可以对 LeapFlow 说 `connect to Telegram` 来开始配置。

<details>
<summary>自定义平台适配器</summary>

自定义平台通过 manifest 与适配器接入，路由、隔离、审批与审计行为保持不变。

</details>

### 可选的只读模型专家

接入受支持的决策、感知或评估模型，而不替换主对话模型。

<details>
<summary>模型专家的配置、诊断与数据边界</summary>

例如，在 TUI 中提出请求：

> 在 http://127.0.0.1:8080/v1 使用 OpenAI provider 和模型 YOUR_SERVED_MODEL，接入一个名为 chooser 的只读决策专家。它在本地处理数据。保持我的对话模型不变；保存之前展示提案并征求我的意见。

即使目录为空，也可以通过智能体自身创建声明。可以读取缓存的可用性与 schema，查询返回只读结果或建议性的推荐。生成的调用不会被执行，分数也不会自动校准。

```bash
leap config llm services show chooser
leap config llm services check chooser
leap config llm services permissions chooser
```

除非提供显式的有界 fixture，这些检查不会联系端点。证据使用调用方自有的会话 ID，并遵循独立的保留/披露同意；localhost 并不能证明处理发生在本地。原生 VLA（vision-language-action）与 WAM（world-action-model）模型的服务/解码、部署资格验证与物理策略授权，仍属于彼此独立的事项。

</details>

## 参考

### 配置

<details>
<summary>设置项、默认值与 profile 隔离</summary>

| 设置 | 默认值 / 作用 |
|---|---|
| `llm.model` / `llm.base_url` | 主模型与端点 |
| `llm.services` | `{}`；可选的、仅在 profile 内声明的专家 |
| `llm.context_length` | `1000000`；运行时上下文预算，不构成对提供方容量的保证 |
| `memory.working_max_tokens` | `0`；随模型上下文窗口缩放；正值表示硬上限 |
| `tools.terminal_session_enabled` | `false` |
| `dashboard.enabled` / `evolution.enabled` | `true` / `false` |

`LEAPFLOW_PROFILE=work leap` 会在 `~/.leapflow/profiles/<name>/` 下选用一套独立的 daemon/配置/密钥库/数据库 profile。

</details>

### 安全与恢复

风险分类与有作用域的授权共同决定审批；危险的 shell 命令与硬件变更受治理，被禁止的破坏性命令仍会被拦截。敏感读取保留隐私同意。插件变更沿用同一套审批机制、沙箱/信任与可回滚的生命周期。

所有执行失败都进入同一条恢复决策路径。未知、部分完成或已提交的副作用禁止盲目重放：先检查当前状态，再按报告的下一步处理。可选的硬件观察建议不构成普遍适用的阻断门槛。取消与中止不同于经验证的任务完成。

### 可选依赖与预览特性

<details>
<summary>安装选项、节点前置条件与预览状态</summary>

| 安装 extra | 用途 |
|---|---|
| `leapflow[web]` | 更完整的网页正文提取 |
| `leapflow[leapcalib]` / `leapflow[vision]` | 数值标定 / OpenCV 预览 |
| `leapflow[robot]` | 机器人/策略学习依赖 |
| `leapflow[benchmark]` | 资格验证集成 |
| `leapflow[leapspace]` | 可选的 AppSpace 沙箱/评估栈 |

LeapBoard 随基础安装提供。厂商 SDK 与 ROS 2 属于独立的节点本地前置条件；`rclpy` 来自 ROS 发行版，而不是 pip extra。

自适应深度执行依据任务证据调整披露范围与推理深度，同时跨轮次复用已缓存的提示词前缀。Workflow Copilot 仍处于预览阶段：预测在内部计算，展示层尚待完成。

</details>

### 进阶用法

<details>
<summary>CLI 内置命令</summary>

| 命令 | 用途 |
|---|---|
| `leap` / `leap "question"` | 交互式 / 一次性入口 |
| `leap teach` / `leap run` / `leap skills` | 录制/导入、执行与管理技能 |
| `leap evolve --session ID` / `leap relearn ID` | 会话证据评分 / 物理轨迹重处理 |
| `leap board` / `leap board status\|stop [--all]` | 打开 / 管理看板服务 |
| `leap hw list\|serve\|stop\|verify\|estop\|…` | 设备/节点操作 |
| `leap daemon start\|stop\|restart\|status` | 共享 daemon 生命周期 |
| `leap config list\|set\|show` / `leap config llm services` | 设置 / 专家声明 |
| `leap doctor` / `leap host doctor` | 系统 / 原生后端诊断 |

各命令的完整选项请查阅其 `--help`。

</details>

<details>
<summary>TUI 内置命令</summary>

| 命令 | 用途 |
|---|---|
| `/teach` / `/skill` | 示范、技能草稿与审阅 |
| `/cancel` · `/skip` · `/pause` · `/resume` · `/queue` · `/drop` | 任务与队列控制 |
| `/status` / `/tool` | 运行时状态与工具发现 |
| `/config` / `/model` / `/usage` | 设置、当前模型与 token/上下文用量 |
| `/board` / `/gateway` | 监控与平台连接 |
| `/orient` | 自适应深度执行与重入 |

`/config` 与 shell 配置保持一致，并重新加载受支持的会话内设置；需要重启才能生效的字段会被明确标注。

</details>

<details>
<summary>教学、媒体导入与评估选项</summary>

| 媒体选项 | 含义 |
|---|---|
| `--goal TEXT` | 锚定示范的任务意图 |
| `--skill NAME` | 命名新草稿，或指定已有技能 |
| `--workcell NODE/CELL` | 建议性地对齐到某个工作单元 |
| `--trajectory ID` | 调用方自有的确切保留**媒体** ID，CLI 与 TUI 一致 |

CLI 的 `--from-video PATH_OR_URL` 可重复指定；TUI 的 `/teach import` 接受多个来源。`LEAPFLOW_LEARNING_MEDIA_IMPORT` 配置导入预算：默认上限为 4 个来源，每个来源 512 MiB、600 秒。请审阅已发布草稿中未解决的条件。

实时控制：`/teach stop`、`/teach pause`、`/teach resume`、`/teach discard`、`/teach skip [n]`、`/teach status` 以及 `/annotate TEXT`。

机器人教学使用显式配置的物理模式：

```text
/teach start "pick and place" --mode=teleop --leader=leader_arm --follower=follower_arm
/teach start "pick and place" --mode=kinesthetic --device=follower_arm
```

已停止的物理教学会话会返回轨迹 ID，可用于 `leap relearn TRAJECTORY_ID`；这与保留媒体的导入不同。`robot.episode_export_dir` 可选择导出已停止的遥操作轨迹。

`leap evolve --session ID [--reason LABEL] [--wait [--timeout SECONDS]] [--json]` 需要运行中的 daemon。`--wait` 等待 teacher 工作到达终态（默认 180 秒）；`--json` 输出机器可读的结果。评分作业完成，并不等于任务成功，也不构成变更能力的授权。

</details>

### 开发

<details>
<summary>开发环境与测试命令</summary>

```bash
make setup
make test                     # lint + 离线单元/组件测试 + 真实 daemon journey
```

定向检查：

```bash
make lint
make test-unit
make test-e2e                  # 基于 cassette 的 journey 与回归不变量
make test-impact BASE=origin/main
make test-live                 # 真实提供方；需要凭据
leap-bench --help              # 可选的资格验证集成需要各自依赖
```

</details>

### 故障排查

<details>
<summary>常见现象与处理方法</summary>

| 现象 | 下一步 |
|---|---|
| `cua-driver not found` / 后端连接失败 | 安装原生驱动并运行 `leap host doctor` |
| 缺少模型凭据 | 使用 `leap config llm key` 或 `/config llm set`；确认已配置的端点/模型 |
| 辅助功能被拒绝 | 在“系统设置 → 隐私与安全性”中授予 macOS 权限 |
| 设备只读 / `writable: 0` | 运行 `leap hw validate` 与 `leap hw verify`；按设备报告的就绪缺口处理 |
| `permit_required` | 生成主机签发密钥，并在节点上配置其公钥；参见 [LeapCalib](src/leapcalib/README.md) |
| 媒体学习无法解码 / 缺少视觉证据 | 检查报告中的来源/解码器与主多模态模型要求；补充证据，但不要执行任务 |
| 节点停机超时 | 检查结构化结果；物理状态仍未经验证 |

</details>

## 许可证

Apache 2.0 — 参见 [LICENSE](LICENSE)。

<div align="center">

**[ModelScope](https://github.com/modelscope)** · [⭐ Star us](https://github.com/modelscope/leapflow/stargazers) · [🐛 报告问题](https://github.com/modelscope/leapflow/issues) · [💬 Discussions](https://github.com/modelscope/leapflow/discussions)

*✨ LeapFlow：从真实实践中学习与演化。*

</div>

<p align="center">
  <em> ❤️ 感谢访问 ✨ LeapFlow !</em><br><br>
  <img src="https://visitor-badge.laobi.icu/badge?page_id=modelscope.leapflow&style=for-the-badge&color=00d4ff" alt="Views">
</p>
