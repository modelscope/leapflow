<div align="center">

# LeapFlow: Everything is a signal.

**English** · [简体中文](README_zh.md)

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

[**Demos**](#demos) · [**Quick Start**](#quick-start) · [**Architecture**](#architecture) · [**Key Features**](#features) · [**Learn & Evolve**](#learn--evolve) · [**Physical AI**](#physical-ai) · [**Reference**](#reference)

</div>

<div align="center">

🛰️ **One Signal Space** &nbsp;•&nbsp; 🦾 **Physical RSI** &nbsp;•&nbsp; 🧩 **Plugin Protocols**<br>
💻 **Coding and Office Agents** &nbsp;•&nbsp; 🔌 **App and IM Bridges** &nbsp;•&nbsp; 🔁 **Learn & Evolve**

</div>

LeapFlow is **Physical RSI (recursive self-improvement) infrastructure**: virtual signals (IM, OS events, web) and physical signals (arms, cameras, instruments, IoT) enter one pipeline for observation, context, decision, and action, and every demonstration and execution outcome returns as evidence for reusable skills, distilled knowledge, and governed capability upgrades.

The same runtime doubles as a desktop agent for coding, office and document work, and third-party apps (Feishu, DingTalk, Telegram, Slack), so software and physical tasks share one loop, one memory, and one approval model.

## Demos

**Bringing general-purpose LLMs into the physical world.** LeapFlow connects models to the Piper X workcell. The model plans from camera observations and device feedback; the robot controller executes the motion.

### From an instruction to a physical action

**Task type:** Pick-and-Place Task<br>
**Result:** Piper X picks up an apple, lifts it, and returns it to the tabletop.

<sub>Planning model: <strong><em>DeepSeek-V4.1-Flash-1214</em></strong></sub>

<p align="center">
<a href="blogs/piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/apple.png"><img src="blogs/piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="Apple pick-and-place: the Piper X workcell on the left and the LeapFlow terminal on the right"></picture></a>
</p>

[Read the apple case](blogs/leapflow-on-real-hardware.en.md#demo-apple) · [Watch the clip](blogs/piper-x/videos/01-apple-pick-and-place.mp4)

### From pick-and-place to a multi-step task

**Task type:** Long-Horizon Contact-Rich Task<br>
**Result:** Piper X writes “LEAP” in a notebook.

<sub>Planning model: <strong><em>GPT-6.3-Astra</em></strong></sub>

<table align="center">
<tr>
<td align="center" valign="top"><a href="blogs/piper-x/videos/04-write-leap-readme.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/write-leap-result.jpg"><img src="blogs/piper-x/images/04-write-leap-preview.webp" width="384" alt="Video preview of Piper X writing LEAP in a notebook"></picture></a></td>
<td align="center" valign="top"><a href="blogs/piper-x/images/write-leap-result.jpg"><img src="blogs/piper-x/images/write-leap-result.jpg" width="384" alt="The letters LEAP written in blue ink in a notebook, with the pen held by Piper X"></a></td>
</tr>
<tr>
<td align="center"><a href="blogs/piper-x/videos/04-write-leap-readme.mp4"><strong>Handwriting</strong></a></td>
<td align="center"><strong>Handwriting close-up</strong></td>
</tr>
</table>

[Read the handwriting case](blogs/leapflow-on-real-hardware.en.md#demo-handwriting)

### From a demonstration to a robot trial

**Task type:** Pick-and-Place from a Demonstration<br>
**Result:** Piper X picks up and displays a box using a [`pick-and-show-box` skill draft](blogs/leapflow-on-real-hardware.en.md#demo-teach) that LeapFlow generated from one demonstration video and a written goal.

<sub>Skill learning model: <strong><em>DeepSeek-V4.1-Flash-1214</em></strong></sub>

<table align="center">
<tr>
<td align="center" valign="top"><a href="blogs/piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/human-demo.png"><img src="blogs/piper-x/images/03a-human-box-demonstration-preview.webp" width="384" alt="Demonstration video of picking up and displaying the box"></picture></a></td>
<td align="center" valign="top"><a href="blogs/piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="blogs/piper-x/images/robot-replay.png"><img src="blogs/piper-x/images/03b-robot-box-skill-execution-preview.webp" width="384" alt="Piper X workcell during the box-handling trial"></picture></a></td>
</tr>
<tr>
<td align="center"><strong>Demonstration video</strong></td>
<td align="center"><strong>Robot trial</strong></td>
</tr>
</table>

[**Explore all four Piper X cases**](blogs/leapflow-on-real-hardware.en.md) · [Specialist-assisted pick-and-place](blogs/leapflow-on-real-hardware.en.md#demo-gum-box) <sub>(Specialist model: <strong><em>Decision 3.0 Nano</em></strong>)</sub>

### Beyond one arm: more devices and multiple nodes

- **Add devices.** With compatible adapters, LeapFlow can read cameras and sensors and invoke supported operations on instruments and other hardware.
- **Connect nodes.** Devices can connect locally or across edge nodes. LeapFlow [routes each request](#physical-ai) to the node that owns the device.

## News

- **v0.13.0** — Durable task continuation with scoped recovery and improved context management for long-running software and hardware tasks.
- **v0.12.0** — LeapBoard runtime task monitoring with session-scoped hardware observations and shared camera previews.

<details>
<summary>Previous releases (v0.11.0 and earlier)</summary>

- **v0.11.0** — Streamlined quick-start and hardware guides, new architecture diagrams, and consolidated offline regression and journey tests.
- **v0.10.0** — Learn & Evolve for hardware: video and trajectory learning into reviewable skill drafts, evidence-driven skill refinement, and verified task outcomes for long-running hardware tasks.
- **v0.9.0** — Optional VLA and decision-model specialists: declarative model services, read-only model queries, session-scoped evidence sharing, and consent-aware service lifecycle management.
- **v0.8.3** — Configurable tool-call budgets and guardrails for repeated calls and long-running tasks.
- **v0.8.2** — Backend RPC reliability, durable monitor delivery, and hardware stream / fleet recovery improvements.
- **v0.8.1** — Report-only hardware observation policy and profile-scoped `leap hw stop` with explicit shutdown consequences.
- **v0.8.0** — Batch motion planning and pluggable view planning for node-local hardware skills.
- **v0.7.0** — LHP hardware fabric and fleet lifecycle, Piper driver, node-local skills, LeapCalib, shared vision, closed-loop execution, and Python 3.10 compatibility.
- **v0.6.0** — Benchmark qualification suite (36 scenarios, 12 external integrations), governed hardware degradation coordinator, failure fingerprints, CUA window-target contract, adaptive context retention.
- **v0.5.0** — LeapRobot: governed robot control, local/remote VLA inference, real-time servo, teleoperation + episode export; hc.v1 descriptors, robot-arm & ROS 2 transports.
- **v0.4.0** — Progressive tool disclosure, prompt-prefix caching, cache-hit telemetry, skill curator, scheduler productization.
- **v0.3.0** — Event-sourced self-evolution pipeline, `leap evolve` CLI, LeapBoard evolution & causal views.
- **v0.2.0** — Teacher/student world-model self-evolution, Hardware Context Protocol (hc.v0), 8 generic hardware tools, LeapBoard hardware lens, device preview pipeline.
- **v0.1.1** — DeepSeek Harness plugin compatibility, restricted Node.js bridge, component-aware verdicts.
- **v0.1.0** — First-class plugins: adaptive evolution, marketplace (Ed25519 signing), sandbox isolation, Gateway adapters.
- **v0.0.9** — Real-time signal pipeline, TUI thinking display, cross-session history, long-task convergence hardening.
- **v0.0.8** — Cross-platform Windows support, journey test layer with cassette-backed CI.
- **v0.0.7** — 1M-class context windows, self-calibrating token estimator, concurrent-TUI session isolation.

</details>

## Community

<details>
<summary>Join the WeChat or DingTalk group</summary>

<div align="center">

**Scan to join the LeapFlow community group**

<table align="center">
  <tr>
    <td align="center" width="240">
      <img src="assets/readme/leapflow-wechat-group-qr.png" width="160" alt="LeapFlow WeChat group QR code"><br>
      <sub>WeChat group</sub>
    </td>
    <td align="center" width="240">
      <img src="assets/readme/leapflow-dingtalk-group-qr.png" width="160" alt="LeapFlow DingTalk group QR code"><br>
      <sub>DingTalk group</sub>
    </td>
  </tr>
</table>

</div>

</details>

## Quick Start

**1. Install** — Python 3.10 or later:

```bash
pip install leapflow
```

<details>
<summary>From source</summary>

```bash
git clone https://github.com/modelscope/leapflow.git
cd leapflow
uv sync --all-extras --no-extra leapspace
```

This development setup includes optional dependencies except LeapSpace. The base install is sufficient to start the TUI.

</details>

**2. Configure an LLM** — launch the interactive TUI:

```bash
leap
```

Set your endpoint and an available model; replace the placeholders:

```text
/config llm set --base-url https://api.openai.com/v1 --model YOUR_MODEL --api-key YOUR_API_KEY
```

Credentials are stored in the local secret vault.

<details>
<summary>Supported endpoints and secure shell setup</summary>

Both transports ship in the base install: OpenAI-compatible endpoints (OpenAI, DashScope, DeepSeek) and native Anthropic Messages; the endpoint decides which format is used.

```bash
leap config llm set --base-url https://api.openai.com/v1 --model YOUR_MODEL
leap config llm key            # prompt for the key without putting it in shell history
```

</details>

**3. Start a task**

```bash
leap                          # interactive TUI
leap "summarize this repo"     # one-shot chat
```

<details>
<summary>Session resume and alternate runtime modes</summary>

```bash
leap --resume SESSION_ID       # resume from the session's original workspace
```

The TUI uses the shared `leapd` daemon by default. `--no-daemon` requests in-process execution. `--mock-host` uses a mock platform instead of native desktop execution; it still needs a configured LLM.

</details>

<details>
<summary>Native desktop execution on macOS</summary>

Screen capture, accessibility, and input injection use the native backend:

```bash
brew install trycua/tap/cua-driver
leap host doctor
```

Grant the required macOS privacy permissions. Coding tools and hardware integrations have their own prerequisites; a mock desktop does not emulate real devices.

</details>

If setup fails, see [Troubleshooting](#troubleshooting).

## Architecture

### Layered View

[![Layered LeapFlow architecture from signal sources through context, OODA, hardware, and learning](assets/readme/leapflow-system-architecture.en.svg)](assets/readme/leapflow-system-architecture.en.svg)

*Layered architecture, from signal sources through context, OODA, hardware, and learning. Solid connections show the per-turn observation/action path; dashed connections show deferred learning and feedback across turns. Open the image for full-size detail.*

Signals pass through ingestion and normalization, shared state, and the context pipeline before the **Observe → Orient → Decide → Act (OODA)** loop selects actions. Action results return as observations. Continuous observation does not require a model call for every sample.

Six responsibilities stay separated: signal sources and normalization, state and context, decision and recovery, actions and hardware, learning and evolution, presentation and operations. Cognition and execution orchestration run in one loop; device and node access stays in the governed hardware layer. The figure is a responsibility map, not exact invocation order or a timing guarantee.

**Physical RSI** connects execution, evidence-based learning, and governed capability updates. Skills, knowledge, and causal records make improvements reusable and inspectable; effectiveness and autonomy still require task- and device-specific validation.

### Everything is a Plugin

Most extension points follow one plugin contract, and every plugin is discovered, injected, and disposed by the same machinery.

<details>
<summary>Plugin extension points</summary>

| Extension kind | Role |
|---|---|
| Tools and IM integrations | Actions the agent can take, and platform bridges |
| Inference providers | Model backends behind one chat interface |
| Passive and active observations | Ambient signals and on-demand probes |
| Device transports and inference strategies | Physical protocols and policy selection |
| Vision processors | Image and video understanding |

</details>

Each client owns its session and workspace binding. Multiple TUIs can share one daemon/profile while every session keeps its own conversation and context state. High-rate hardware control stays in the device-owning node.

## Features

### Coding & Desktop

Locate → read → edit → verify code, with native desktop actions when the backend is configured. Ask `leap "summarize this repo"` for orientation, then request a scoped change and verification. Tool availability is discoverable in the TUI through `/tool`.

<details>
<summary>Coding and desktop tool reference</summary>

| Tool | Purpose |
|---|---|
| `repo_map` | Languages, structure, and entry points |
| `code_search` / `code_intel` | Regex search and Python document symbols |
| `edit_file` | Anchored replacements or unified diffs; ambiguous edits are rejected |
| `git_query` / `git_write` | Structured repository operations |
| `test_run` / `lint_check` | Detect and run test/lint suites |
| `web_fetch` | Read-only page/API fetching |
| `terminal_session` | Persistent shell sessions, opt-in |

</details>

### Learn & Evolve

[![Demonstration learning, execution feedback, and capability evolution with accumulated knowledge and causal records](assets/readme/leapflow-learn-evolve.en.svg)](assets/readme/leapflow-learn-evolve.en.svg)

*Learning and evolution path overview. Solid arrows show primary processing; dashed arrows show conditional requirements and cross-session feedback. Each path has its own trigger and lifecycle.*

<details>
<summary>Learning paths, stages, and outputs</summary>

| Path | Four stages | Output / continuation |
|---|---|---|
| Demonstration learning | Evidence acquisition → understanding/assessment → capability alignment → draft publication | Retained evidence, a new DRAFT skill, or an existing-skill revision proposal |
| Execution feedback | Execution evidence → session finalization → retrospective evaluation → knowledge/skill feedback | Distilled knowledge and reviewable revisions; teacher acquisition hypotheses need further validation |
| Capability evolution | Evidence-based requirement → live capability resolution → governed change → effect verification | Reuse/no-op when installed capabilities suffice; applicable unmet requirements may enter governed change |

</details>

Skills, distilled knowledge, capability catalog/trust, and causal records accumulate across these paths. Records include rejected and no-op branches, explaining why a capability did or did not change.

**Evidence, recommendations, and authority are separate.** Knowledge support, authorization, and observed effect are independent questions. A draft, model confidence score, teacher recommendation, or environmental change grants no execution authority or approval exemption.

**Learn from finite media** — supply a local file or HTTP(S) URL with a goal:

```text
/teach import ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

Import starts neither a live recorder nor physical actions. Visual understanding uses the configured primary multimodal model, with bounded evidence and analysis budgets. Publication depends on learnability assessment; unresolved issues can retain evidence without producing a draft. Review any draft before requesting reuse.

<details>
<summary>CLI import, live teaching, skill review, and evaluation</summary>

```bash
leap teach --from-video ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

A published draft pairs readable `SKILL.md` with digest-bound `task.json`: intent, roles, subtasks, conditions, references, and unresolved requirements. Capability alignment is advisory; historical evidence and a saved draft do not establish current motion readiness.

**Record a live demonstration** — desktop or separately configured robot teaching:

```text
/teach start "open Safari and bookmark this page"
/annotate switch to reader view first
/teach stop
```

CLI entry: `leap teach "open Safari and bookmark this page"`. Pause, resume, discard, and noise-marking controls are listed in [Advanced usage](#advanced-usage).

**Review, then explicitly request reuse:**

```text
/skill
/skill show organize-inbox
/skill review
/skill approve SUGGESTION_ID
```

```bash
leap run --skill organize-inbox
```

New drafts and revision proposals are different outputs; approve only a reviewed suggestion. Skills accrue maturity through observed success: `DRAFT → CANDIDATE → VERIFIED → PRODUCTION`. Physical execution retains previews, scoped approvals, native prerequisites, and uncertain-effect protection.

**Evaluate execution evidence:**

```bash
leap evolve --session SESSION_ID --reason manual --wait
leap board evolution
```

The daemon seals new evidence for the named session and queues durable teacher work. Grading can run while capability proposals are disabled. Enable proposals explicitly with `leap config set evolution.enabled true` (default `false`); task relevance, live resolution, policy, validation, approval, and lifecycle still govern changes.

</details>

Task progress distinguishes committed stages from verified outcomes. Completed tool calls or motion do not prove whole-task success; fresh measurements or appropriate independent observations must support required conditions.

### Physical AI

#### Hardware Protocols and Device Access

[![YAML device descriptions, HCP operations, and an LHP network of local and compute nodes](assets/readme/leapflow-hardware-stack.en.svg)](assets/readme/leapflow-hardware-stack.en.svg)

*Device descriptions and multi-node networking. Each node owns a device group; local deployment is the single-node case.*

A **node** owns a device group. HCP (Hardware Context Protocol) describes the devices and their operations; LHP (LeapFlow Hardware Protocol) discovers devices and routes requests to their owning nodes.

<details>
<summary>Hardware access components and device declarations</summary>

| Component | Role | Scope |
|---|---|---|
| HCP — Hardware Context Protocol | Uniform device descriptions and read, write, probe, and halt operations | Description and operation formats are independent of node location. |
| LHP — LeapFlow Hardware Protocol | Host–node connections, device discovery, request routing, and state aggregation | Local deployment is the single-node case; other devices execute on their owning nodes. |
| Device adapter | Connections to robotics protocols, external services, and vendor drivers | Runs on the owning node and handles actual communication. |

A **node** is the runtime owning a device group; the **fabric** is the LHP device network. YAML describes identity, channels, safety ranges, and connection settings. A declared device is validated before use; the operations look uniform everywhere, while a new protocol or vendor SDK still needs its own integration and device validation.

</details>

#### Multi-node Networking and Device Operation Flow

Nodes may own heterogeneous arms, cameras, sensors, and instruments. High-rate sampling and servo control stay near devices; task-relevant derived observations feed later decisions.

“Checks and approval” does not mean write approval for read-only inspection or halt: privacy-sensitive observations retain their own consent, and `hw_estop` requires no approval. Writes retain declared safety envelopes, scoped permits, leases, and node-local checks.

The host reasons about goals; node-local skills plan and execute near devices. For an actuating skill, request a **plan → review/approve its digest → run → inspect status and fresh outcome evidence**. Approval is scoped to that plan; unrelated motions are not authorized.

<details>
<summary>Device operation diagram and example TUI request</summary>

[![Checked task requests become HCP operations, route through LHP to device owners, and return observations and results](assets/readme/leapflow-hardware-access.en.svg)](assets/readme/leapflow-hardware-access.en.svg)

*Device operation flow. Local and remote devices use the same operation model; results return along the request path.*

Task request → applicable state/safety/approval checks → HCP operation → LHP routing by device identity → owner-node checks → adapter/device → uniform observations and results.

Example TUI request: “Plan the selected motion skill for my workcell. Show its parameters and digest, ask me to approve that exact plan, then run it and report status with fresh outcome evidence.”

</details>

<details>
<summary>Hardware tools and bundled capabilities</summary>

| Group | Tools | Boundary |
|---|---|---|
| Inspect | `hw_list` · `hw_describe` · `hw_read` · `hw_status` | read-only; privacy consent where applicable |
| Act | `hw_configure` · `hw_actuate` · `hw_dispense` · `hw_batch_actuate` | approval and device safety |
| Halt | `hw_estop` | no approval; reports `stop_effect` / `stop_verified` |
| Control | `hw_control_start` · `hw_control_stop` · `hw_control_status` | leased deadman |
| Fleet | `hw_fleet_status` · `hw_fleet_discover` · `hw_fleet_reconnect` · `hw_fleet_halt_all` | multi-node health, discovery, recovery, and halt |
| Skills | `hw_skill_list` · `hw_skill_run` · `hw_skill_status` · `hw_skill_stop` | node-local; actuating runs use plan-digest approval |
| Data | `hw_skill_label` | label recorded outcomes |

Bundled integrations include Piper/Feetech arms, RealSense cameras, ROS 2 transports, model services, and node skills for calibration, perception, grasp proposals, motion sequences, and policies. Driver SDKs and optional dependencies install on their owning nodes.

Model inference alone never actuates a device. Policy use stays behind node-local skills with plan-digest approval; native serving and physical qualification are separate requirements. Episode recording/export supports a separate offline training workflow.

</details>

<details>
<summary>Host + node setup (recommended for distributed devices)</summary>

Install compatible LeapFlow revisions on both sides; prepare the node's device/workcell declarations and vendor drivers first.

```bash
# Host: generate a permit issuer key; transfer only its public PEM block to the node.
leap hw permit-key

# Node: set a private shared token and the host's public-key file.
export LEAPFLOW_LHP_TOKEN='YOUR_SHARED_TOKEN'
export LEAPFLOW_LHP_PERMIT_ISSUER_KEYS="$HOME/host-permit.pub.pem"
leap hw serve --node-id edge01 --host 0.0.0.0 --port 8767

# Host: point the fleet at the node; use the same private token.
export EDGE_LHP_TOKEN='YOUR_SHARED_TOKEN'
export LEAPFLOW_FLEET_NODES='[{"node_id":"edge01","endpoint":"tcp://NODE_ADDRESS:8767","token_env":"EDGE_LHP_TOKEN"}]'
leap daemon restart
leap hw list
```

Local-host deployment loads adapters locally; a node can also run independently. Network tokens authenticate connections; signed permits and device verification separately govern actuation.

Stop a node **on that node, with the same user/profile**:

```bash
leap hw stop --node-id edge01
```

**Stopping the service is not power-off, parking, or verified physical safety.** The arm may remain energized; posture, torque, and object retention after disconnect are unverified. Node monitoring/deadman and remote intervention through that node become unavailable. Keep hardware attended and follow its physical safety procedures.

</details>

<details>
<summary>Device onboarding and calibration</summary>

```bash
leap hw init my_sensor
leap hw validate my_sensor
leap hw probe my_sensor
leap hw verify my_sensor --as operator
```

Unverified or halt-less actuators remain read-only. Permits are Ed25519-signed, nonce/TTL-bound, and checked on the node; trust is earned through observed success. Local halt remains available without approval, including during network loss.

Follow the [LeapCalib quickstart](src/leapcalib/README.md) for arm/camera calibration. Calibration does not certify every grasp or policy; the selected operation owns its required evidence.

</details>

### LeapBoard

Real-time, server-driven dashboards for session analysis, hardware, and evolution. Open the dashboard with `/board`.

<details>
<summary>Dashboard commands and custom views</summary>

```text
/board hardware
/board finance
/board templates add ./custom.yaml
```

YAML templates add views without board code. Peripheral discovery, previews, and settings use the same runtime consent and write paths.

</details>

### Gateway

IM integrations (Feishu, DingTalk, Telegram, Slack) extend the signal boundary. Inbound events are normalized, classified, filtered, and routed to isolated chat sessions. To start setup, ask LeapFlow to `connect to Telegram`.

<details>
<summary>Custom platform adapters</summary>

A custom platform is added through a manifest and adapter, leaving routing, isolation, approval, and audit behavior unchanged.

</details>

### Optional Read-only Model Specialists

Connect a supported decision, perception, or evaluation model without replacing primary chat.

<details>
<summary>Specialist setup, diagnostics, and data boundaries</summary>

For example, ask in the TUI:

> Connect a read-only decision specialist named chooser at http://127.0.0.1:8080/v1 using the OpenAI provider and model YOUR_SERVED_MODEL. It processes data locally. Keep my chat model unchanged; show the proposal and ask before saving.

Declarations can be created through the agent itself, even while the catalog is empty. Cached availability and schema are readable, and queries return read-only results or advisory recommendations. Generated calls never execute and scores are not automatically calibrated.

```bash
leap config llm services show chooser
leap config llm services check chooser
leap config llm services permissions chooser
```

These checks do not contact an endpoint without an explicit bounded fixture. Evidence uses caller-owned session IDs and separate retention/disclosure consent; localhost does not prove local processing. Native vision-language-action (VLA) or world-action-model (WAM) serving/decoding, deployment qualification, and physical-policy authorization remain separate.

</details>

## Reference

### Configuration

<details>
<summary>Settings, defaults, and profile isolation</summary>

| Setting | Default / role |
|---|---|
| `llm.model` / `llm.base_url` | Primary model and endpoint |
| `llm.services` | `{}`; optional profile-only specialists |
| `llm.context_length` | `1000000`; runtime context budget, not a provider-capacity guarantee |
| `memory.working_max_tokens` | `0`; scales with the model context window; positive values set a hard cap |
| `tools.terminal_session_enabled` | `false` |
| `dashboard.enabled` / `evolution.enabled` | `true` / `false` |

`LEAPFLOW_PROFILE=work leap` selects an independent daemon/config/vault/database profile under `~/.leapflow/profiles/<name>/`.

</details>

### Safety and Recovery

Risk classification and scoped grants determine approval; dangerous shell commands and hardware mutations are governed, while prohibited destructive commands remain blocked. Sensitive reads retain privacy consent. Plugin mutations use the same approval machinery, sandbox/trust, and reversible lifecycle.

All execution failures enter one recovery decision path. Unknown, partial, or committed side effects prevent blind replay: inspect current state and follow the reported next step. Optional hardware observation advisories are not universal blocking gates. Cancellation and halt are distinct from verified task completion.

### Optional Dependencies and Preview Features

<details>
<summary>Install extras, node prerequisites, and preview status</summary>

| Install extra | Purpose |
|---|---|
| `leapflow[web]` | Enhanced page-content extraction |
| `leapflow[leapcalib]` / `leapflow[vision]` | Numerical calibration / OpenCV previews |
| `leapflow[robot]` | Robot/policy-learning dependencies |
| `leapflow[benchmark]` | Qualification integrations |
| `leapflow[leapspace]` | Optional AppSpace sandbox/evaluation stack |

LeapBoard ships in the base install. Vendor SDKs and ROS 2 are separate node-local prerequisites; `rclpy` comes from the ROS distribution, not a pip extra.

Adaptive-depth execution adjusts disclosure and reasoning to task evidence while reusing the cached prompt prefix across turns. Workflow Copilot remains a preview: predictions are computed internally; the display overlay is pending.

</details>

### Advanced usage

<details>
<summary>CLI built-in commands</summary>

| Command | Purpose |
|---|---|
| `leap` / `leap "question"` | Interactive / one-shot entry |
| `leap teach` / `leap run` / `leap skills` | Record/import, execute, and manage skills |
| `leap evolve --session ID` / `leap relearn ID` | Session evidence grading / physical trajectory reprocessing |
| `leap board` / `leap board status\|stop [--all]` | Open / manage board servers |
| `leap hw list\|serve\|stop\|verify\|estop\|…` | Device/node operations |
| `leap daemon start\|stop\|restart\|status` | Shared daemon lifecycle |
| `leap config list\|set\|show` / `leap config llm services` | Settings / specialist declarations |
| `leap doctor` / `leap host doctor` | System / native-backend diagnostics |

Use each command's `--help` for full options.

</details>

<details>
<summary>TUI built-in commands</summary>

| Command | Purpose |
|---|---|
| `/teach` / `/skill` | Demonstrations, skill drafts, and review |
| `/cancel` · `/skip` · `/pause` · `/resume` · `/queue` · `/drop` | Task and queue control |
| `/status` / `/tool` | Runtime status and tool discovery |
| `/config` / `/model` / `/usage` | Settings, active model, and token/context usage |
| `/board` / `/gateway` | Monitoring and platform connections |
| `/orient` | Adaptive-depth execution and re-entries |

`/config` mirrors shell configuration and reloads supported active-session settings; restart-required fields are reported as such.

</details>

<details>
<summary>Teaching, media import, and evaluation options</summary>

| Media option | Meaning |
|---|---|
| `--goal TEXT` | Ground the demonstrated task intent |
| `--skill NAME` | Name a new draft or target an existing skill |
| `--workcell NODE/CELL` | Advisory alignment to a workcell |
| `--trajectory ID` | Exact caller-owned retained **media** ID, in both CLI and TUI |

CLI `--from-video PATH_OR_URL` is repeatable; TUI `/teach import` accepts multiple sources. `LEAPFLOW_LEARNING_MEDIA_IMPORT` configures import budgets: defaults are four sources, 512 MiB and 600 seconds per source. Review unresolved conditions in published drafts.

Live controls: `/teach stop`, `/teach pause`, `/teach resume`, `/teach discard`, `/teach skip [n]`, `/teach status`, and `/annotate TEXT`.

Robot teaching uses explicitly configured physical modes:

```text
/teach start "pick and place" --mode=teleop --leader=leader_arm --follower=follower_arm
/teach start "pick and place" --mode=kinesthetic --device=follower_arm
```

A stopped physical teaching session returns a trajectory ID for `leap relearn TRAJECTORY_ID`; this is distinct from retained-media import. `robot.episode_export_dir` optionally exports stopped teleop trajectories.

`leap evolve --session ID [--reason LABEL] [--wait [--timeout SECONDS]] [--json]` requires a running daemon. `--wait` waits for terminal teacher work (default 180 seconds); `--json` emits machine-readable results. A completed grading job is not proof of task success or authorization to change capabilities.

</details>

### Development

<details>
<summary>Development setup and test commands</summary>

```bash
make setup
make test                     # lint + offline units/components + real daemon journeys
```

Focused checks:

```bash
make lint
make test-unit
make test-e2e                  # cassette-backed journeys and regression invariants
make test-impact BASE=origin/main
make test-live                 # real provider; requires credentials
leap-bench --help              # optional qualification integrations need their dependencies
```

</details>

### Troubleshooting

<details>
<summary>Common symptoms and next steps</summary>

| Symptom | Next step |
|---|---|
| `cua-driver not found` / backend connection failure | Install the native driver and run `leap host doctor` |
| Missing LLM credentials | `leap config llm key` or `/config llm set`; confirm the configured endpoint/model |
| Accessibility denied | Grant macOS permissions in System Settings → Privacy & Security |
| Device read-only / `writable: 0` | Run `leap hw validate` and `leap hw verify`; follow the device's reported readiness gaps |
| `permit_required` | Generate the host issuer key and configure its public key on the node; see [LeapCalib](src/leapcalib/README.md) |
| Media learning cannot decode / lacks visual evidence | Check the reported source/decoder and primary multimodal-model requirements; supplement evidence without executing the task |
| Node stop timed out | Inspect the structured outcome; physical state remains unverified |

</details>

## License

Apache 2.0 — see [LICENSE](LICENSE).

<div align="center">

**[ModelScope](https://github.com/modelscope)** · [⭐ Star us](https://github.com/modelscope/leapflow/stargazers) · [🐛 Report a bug](https://github.com/modelscope/leapflow/issues) · [💬 Discussions](https://github.com/modelscope/leapflow/discussions)

*✨ LeapFlow: Learning and evolving from actual practice.*

</div>

<p align="center">
  <em> ❤️ Thanks for Visiting ✨ LeapFlow !</em><br><br>
  <img src="https://visitor-badge.laobi.icu/badge?page_id=modelscope.leapflow&style=for-the-badge&color=00d4ff" alt="Views">
</p>
