# LeapFlow

**Everything is a signal**

LeapFlow is a signal-driven agent framework for coding, desktop workflows, and physical tasks. Virtual signals (IM, OS events, web) and physical signals (arms, cameras, instruments, IoT) enter one pipeline for observation, context, decision, and action. Demonstrations and execution evidence support reusable skills, knowledge, and governed capability improvements.

[Quick Start](#quick-start) · [Architecture](#architecture) · [Learn & Evolve](#learn--evolve) · [Physical AI](#physical-ai) · [Reference](#reference) · [Documentation](https://wangxingjun778.github.io/leapflow-web/docs/)

### News

- **v0.10.0** — Learn & Evolve for hardware: video and trajectory learning into reviewable skill drafts, evidence-driven skill refinement, and verified task outcomes for long-running hardware tasks.
- **v0.9.0** — Optional VLA and decision-model specialists: declarative model services, read-only model queries, session-scoped evidence sharing, and consent-aware service lifecycle management.

<details>
<summary>Previous releases (v0.8.3 and earlier)</summary>

- **v0.8.3** — Configurable tool-call budgets and guardrails for repeated calls and long-running tasks.
- **v0.8.2** — Backend RPC reliability, durable monitor delivery, and hardware stream / fleet recovery improvements.
- **v0.8.1** — Report-only hardware observation policy and profile-scoped `leap hw stop` with explicit shutdown consequences.
- **v0.8.0** — Batch motion planning and pluggable view planning for node-local hardware skills.
- **v0.7.0** — LHP hardware fabric and fleet lifecycle, Piper driver, node-local skills, LeapCalib, shared vision, closed-loop execution, and Python 3.10 compatibility.
- **v0.6.0** — Benchmark qualification suite (36 scenarios, 12 external integrations), governed hardware degradation coordinator, failure fingerprints, CUA window-target contract, adaptive context retention.
- **v0.5.0** — LeapRobot: governed robot control, local/remote VLA inference, real-time servo, teleoperation + episode export; hc.v1 descriptors, robot-arm & ROS 2 transports.
- **v0.4.0** — Engine decomposition (6 delegates, 5 sub-packages), BM25 progressive tool disclosure, PCD prefix-commitment, cache-hit telemetry, skill curator, scheduler productization.
- **v0.3.0** — Event-sourced self-evolution pipeline, `leap evolve` CLI, LeapBoard evolution & causal views.
- **v0.2.0** — Teacher/student world-model self-evolution, Hardware Context Protocol (hc.v0), 8 generic hardware tools, LeapBoard hardware lens, device preview pipeline.
- **v0.1.1** — DeepSeek Harness plugin compatibility, restricted Node.js bridge, component-aware verdicts.
- **v0.1.0** — First-class plugin subsystem: adaptive evolution, marketplace (Ed25519 signing), sandbox isolation, Gateway adapter registry.
- **v0.0.9** — Real-time signal pipeline, TUI thinking display, cross-session history, long-task convergence hardening.
- **v0.0.8** — Cross-platform Windows support (DaemonTransport), journey test layer with cassette-backed CI.
- **v0.0.7** — 1M-class context windows, self-calibrating token estimator, concurrent-TUI session isolation.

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

Credentials are stored in the local secret vault. OpenAI-compatible endpoints include OpenAI, DashScope, and DeepSeek; native Anthropic Messages support requires `pip install 'leapflow[anthropic]'` and an appropriate endpoint.

<details>
<summary>Secure shell setup</summary>

```bash
leap config llm set --base-url https://api.openai.com/v1 --model YOUR_MODEL
leap config llm key            # prompt for the key without putting it in shell history
```

</details>

**3. Start a task**

```bash
leap                          # interactive TUI
leap "summarize this repo"     # one-shot chat
leap --resume SESSION_ID       # resume from the session's original workspace
```

The TUI uses the shared `leapd` daemon by default. `--no-daemon` requests in-process execution. `--mock-host` uses a mock platform instead of native desktop execution; it still needs a configured LLM.

<details>
<summary>Native desktop execution on macOS</summary>

Screen capture, accessibility, and input injection use the native backend:

```bash
brew install trycua/tap/cua-driver
leap host doctor
```

Grant the required macOS privacy permissions. Coding tools and hardware integrations have their own prerequisites; a mock desktop does not emulate real devices.

</details>

## Architecture

### Layered View

[![Layered LeapFlow architecture from signal sources through context, OODA, hardware, and learning](assets/readme/leapflow-system-architecture.en.svg)](assets/readme/leapflow-system-architecture.en.svg)

*Layered architecture, from the English architecture wiki's section 3.1. Solid connections show the per-turn observation/action path; dashed connections show deferred learning and feedback across turns. Open the image for full-size detail.*

Signals pass through ingestion and normalization, bus/state, and the context pipeline before the **Observe → Orient → Decide → Act (OODA)** loop selects actions. Action results return as observations. Continuous observation does not require a model call for every sample.

| Responsibility | Implementation |
|---|---|
| Sources and normalization | `perception/`, `gateway/`, `platform/`, hardware drivers |
| State and context | `memory/`, `storage/`, `engine/context/`, prompt assembly and caching |
| Decision and recovery | `engine/`, tool dispatch, task planning, `engine/recovery/` |
| Actions and hardware | `tools/`, `skills/`, `hardware/`, node-local skills and transports |
| Learning and evolution | `learning/`, `world_model/`, `evolution/`, plugin lifecycle |
| Presentation and operations | `cli/`, `daemon/`, `dashboard/`, `monitor/` |

The OODA engine owns cognition and execution orchestration; the hardware plane owns governed device/node access. The figure is a responsibility map, not exact invocation order or a timing guarantee.

**Physical Recursive Self-Improvement (RSI)** connects execution, evidence-based learning, and governed capability updates. Skills, knowledge, and causal records make improvements reusable and inspectable; effectiveness and autonomy still require task- and device-specific validation.

### Everything is a Plugin

Most extension points use `typing.Protocol` with runtime-checkable contracts. The LLM invocation base class remains an abstract base class (ABC). Plugin registration, publication, cleanup, trust, and hot reload compose capabilities without vendor-specific logic in the core.

| Extension | Role |
|---|---|
| `ToolPlugin` / `GatewayAdapterPlugin` | Tools and IM integrations |
| `LLMProviderPlugin` | Inference providers |
| `SignalSource` / `ActiveSignalSource` | Passive and active observations |
| `HardwareTransport` / `InferenceStrategy` | Device protocols and policy inference |
| `CVProcessor` | Computer-vision processors |

Each client owns its session and workspace binding. Multiple TUIs can share one daemon/profile while their session engines retain independent conversation and context state. High-rate hardware control stays in the device-owning node.

Plugin authoring and lifecycle: [integration guide](https://wangxingjun778.github.io/leapflow-web/docs/extending/plugin-development/) · [governance contract](https://wangxingjun778.github.io/leapflow-web/docs/extending/plugin-lifecycle/).

## Features

### Coding & Desktop

Locate → read → edit → verify code, with native desktop actions when the backend is configured:

| Tool | Purpose |
|---|---|
| `repo_map` | Languages, structure, and entry points |
| `code_search` / `code_intel` | Regex search and Python document symbols |
| `edit_file` | Anchored replacements or unified diffs; ambiguous edits are rejected |
| `git_query` / `git_write` | Structured repository operations |
| `test_run` / `lint_check` | Detect and run test/lint suites |
| `web_fetch` | Read-only page/API fetching |
| `terminal_session` | Persistent shell sessions, opt-in |

Ask `leap "summarize this repo"` for orientation, then request a scoped change and verification. Tool availability is discoverable in the TUI through `/tool`.

### Learn & Evolve

[![Demonstration learning, execution feedback, and capability evolution with accumulated knowledge and causal records](assets/readme/leapflow-learn-evolve.en.svg)](assets/readme/leapflow-learn-evolve.en.svg)

*Learning and evolution path overview, from English wiki section 8.2. Solid arrows show primary processing; dashed arrows show conditional requirements and cross-session feedback. Each path has its own trigger and lifecycle.*

| Path | Four stages | Output / continuation |
|---|---|---|
| Demonstration learning | Evidence acquisition → understanding/assessment → capability alignment → draft publication | Retained evidence, a new DRAFT skill, or an existing-skill revision proposal |
| Execution feedback | Execution evidence → session finalization → retrospective evaluation → knowledge/skill feedback | Distilled knowledge and reviewable revisions; teacher acquisition hypotheses need further validation |
| Capability evolution | Evidence-based requirement → live capability resolution → governed change → effect verification | Reuse/no-op when installed capabilities suffice; applicable unmet requirements may enter governed change |

Skills, distilled knowledge, capability catalog/trust, and causal records accumulate across these paths. Records include rejected and no-op branches, explaining why a capability did or did not change.

**Evidence, recommendations, and authority are separate.** Knowledge support, authorization, and observed effect are independent questions. A draft, model confidence score, teacher recommendation, or environmental change grants no execution authority or approval exemption.

**Learn from finite media** — supply a local file or HTTP(S) URL with a goal:

```text
/teach import ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

```bash
leap teach --from-video ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

Import starts neither a live recorder nor physical actions. Visual understanding uses the configured primary multimodal model, with bounded evidence and analysis budgets. Publication depends on learnability assessment; unresolved issues can retain evidence without producing a draft.

A published draft pairs readable `SKILL.md` with digest-bound `task.json`: intent, roles, subtasks, conditions, references, and unresolved requirements. Capability alignment is advisory; historical evidence and a saved draft do not establish current motion readiness.

**Record a live demonstration** — desktop or separately configured robot teaching:

```text
/teach start "open Safari and bookmark this page"
/annotate switch to reader view first
/teach stop
```

CLI entry: `leap teach "open Safari and bookmark this page"`. Pause, resume, discard, and noise-marking controls are in the [reference](#learn--evolve-reference).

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

Task progress distinguishes committed stages from verified outcomes. Completed tool calls or motion do not prove whole-task success; fresh measurements or appropriate independent observations must support required conditions.

More: [Learn & Evolve reference](#learn--evolve-reference) · [world-model and evolution design](https://wangxingjun778.github.io/leapflow-web/docs/architecture/harness-evolution/).

### Physical AI

#### Hardware Protocols and Device Access

[![YAML device descriptions, HCP operations, and an LHP network of local and compute nodes](assets/readme/leapflow-hardware-stack.en.svg)](assets/readme/leapflow-hardware-stack.en.svg)

*Device descriptions and multi-node networking, from the English wiki's Hardware Protocols and Device Access section. Each node owns a device group; local deployment is the single-node case.*

**Hardware access components (wiki Table 7a)**

| Component | Role | Scope |
|---|---|---|
| HCP — Hardware Context Protocol | Uniform device descriptions and read, write, probe, and halt operations | Description and operation formats are independent of node location. |
| LHP — LeapFlow Hardware Protocol | Host–node connections, device discovery, request routing, and state aggregation | Local deployment is the single-node case; other devices execute on their owning nodes. |
| Device adapter | Connections to robotics protocols, external services, and vendor drivers | Loads in the device-owning process and handles actual communication. |

A **node** is the runtime owning a device group; the **fabric** is the LHP device network. YAML describes identity, channels, safety ranges, and connection settings. Admission exposes uniform operations through an installed adapter; a new protocol or vendor SDK still needs its integration and device validation.

#### Multi-node Networking and Device Operation Flow

[![Checked task requests become HCP operations, route through LHP to device owners, and return observations and results](assets/readme/leapflow-hardware-access.en.svg)](assets/readme/leapflow-hardware-access.en.svg)

*Device operation flow, from English wiki section 6.3. Local and remote devices use the same operation model; results return along the request path.*

Task request → applicable state/safety/approval checks → HCP operation → LHP routing by device identity → owner-node checks → adapter/device → uniform observations and results. Nodes may own heterogeneous arms, cameras, sensors, and instruments. High-rate sampling and servo control stay near devices; task-relevant derived observations feed later decisions.

“Checks and approval” does not mean write approval for read-only inspection or halt: privacy-sensitive observations retain their own consent, and `hw_estop` requires no approval. Writes retain declared safety envelopes, scoped permits, leases, and node-local checks.

The host reasons about goals; node-local skills plan and execute near devices. For an actuating skill, request a **plan → review/approve its digest → run → inspect status and fresh outcome evidence**. Approval is scoped to that plan; unrelated motions are not authorized.

Example TUI request: “Plan the selected motion skill for my workcell. Show its parameters and digest, ask me to approve that exact plan, then run it and report status with fresh outcome evidence.”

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

Model inference alone never actuates a device. Policy use stays behind `hw_skill_*` / `policy.run`; native serving and physical qualification are separate requirements. Episode recording/export supports a separate offline training workflow.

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

Full setup, stop outcomes, timeout behavior, and restart instructions: [node operations](https://wangxingjun778.github.io/leapflow-web/docs/hardware/peripheral-reference/#11-hostnode-setup-and-node-operations).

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

Follow the [LeapCalib quickstart](src/leapcalib/README.md) for arm/camera calibration and the [device readiness guide](https://wangxingjun778.github.io/leapflow-web/docs/hardware/readiness-reference/). Calibration does not certify every grasp or policy; the selected operation owns its required evidence.

</details>

### LeapBoard

```text
/board
/board hardware
/board finance
/board templates add ./custom.yaml
```

Real-time, server-driven dashboards for session analysis, hardware, and evolution. YAML templates add views without board code. [Peripheral discovery, previews, and settings](https://wangxingjun778.github.io/leapflow-web/docs/hardware/peripheral-reference/) use the same runtime consent and write paths.

### Gateway

```text
connect to Telegram
```

IM integrations (Feishu, DingTalk, Telegram, Slack) extend the signal boundary. Inbound events are normalized, classified, filtered, and routed to isolated chat sessions; setup is conversational. A custom platform supplies a manifest and adapter rather than changing gateway core.

### Optional Read-only Model Specialists

Connect a supported decision, perception, or evaluation model without replacing primary chat. For example, ask in the TUI:

> Connect a read-only decision specialist named chooser at http://127.0.0.1:8080/v1 using the OpenAI provider and model YOUR_SERVED_MODEL. It processes data locally. Keep my chat model unchanged; show the proposal and ask before saving.

The discoverable `config_model_service` tool manages declarations even with an empty catalog. `model_describe` reads cached availability/schema; `model_query` returns read-only results or advisory recommendations. Generated calls never execute and scores are not automatically calibrated.

```bash
leap config llm services show chooser
leap config llm services check chooser
leap config llm services permissions chooser
```

These checks do not contact an endpoint without an explicit bounded fixture. Evidence uses caller-owned session IDs and separate retention/disclosure consent; localhost does not prove local processing. Native vision-language-action (VLA) or world-action-model (WAM) serving/decoding, deployment qualification, and physical-policy authorization remain separate.

Declarations and bounded fixtures: [model-service integration](https://wangxingjun778.github.io/leapflow-web/docs/extending/plugin-development/#structured-model-services). Toggles, revocation, locality, and evidence retention: [specialist lifecycle](https://wangxingjun778.github.io/leapflow-web/docs/extending/plugin-lifecycle/#specialist-service-lifecycle).

## Reference

### TUI Commands

| Command | Purpose |
|---|---|
| `/teach` / `/skill` | Demonstrations, skill drafts, and review |
| `/cancel` · `/skip` · `/pause` · `/resume` · `/queue` · `/drop` | Task and queue control |
| `/status` / `/tool` | Runtime status and tool discovery |
| `/config` / `/model` / `/usage` | Settings, active model, and token/context usage |
| `/board` / `/gateway` | Monitoring and platform connections |
| `/orient` | Adaptive-depth execution and re-entries |

### Learn & Evolve Reference

<details>
<summary>Media, live teaching, and evidence evaluation</summary>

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

### CLI and Configuration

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

Use each command's `--help` for full options. `/config` mirrors shell configuration and reloads supported active-session settings; restart-required fields are reported as such.

| Setting | Default / role |
|---|---|
| `llm.model` / `llm.base_url` | Primary model and endpoint |
| `llm.services` | `{}`; optional profile-only specialists |
| `llm.context_length` | `1000000`; runtime context budget, not a provider-capacity guarantee |
| `memory.working_max_tokens` | `0`; scales with the model context window; positive values set a hard cap |
| `tools.terminal_session_enabled` | `false` |
| `dashboard.enabled` / `evolution.enabled` | `true` / `false` |

`LEAPFLOW_PROFILE=work leap` selects an independent daemon/config/vault/database profile under `~/.leapflow/profiles/<name>/`.

### Safety and Recovery

Risk classification and scoped grants determine approval; dangerous shell commands and hardware mutations are governed, while prohibited destructive commands remain blocked. Sensitive reads retain privacy consent. Plugin mutations use the same approval machinery, sandbox/trust, and reversible lifecycle.

All execution failures enter the typed recovery path. Unknown, partial, or committed side effects prevent blind replay: inspect current state and follow the reported next step. Optional hardware observation advisories are not universal blocking gates. Cancellation and halt are distinct from verified task completion.

### Optional Dependencies and Preview Features

| Install extra | Purpose |
|---|---|
| `leapflow[anthropic]` | Native Anthropic Messages provider |
| `leapflow[web]` | Enhanced page-content extraction |
| `leapflow[leapcalib]` / `leapflow[vision]` | Numerical calibration / OpenCV previews |
| `leapflow[robot]` | Robot/policy-learning dependencies |
| `leapflow[benchmark]` | Qualification integrations |
| `leapflow[leapspace]` | Optional AppSpace sandbox/evaluation stack |

LeapBoard ships in the base install. Vendor SDKs and ROS 2 are separate node-local prerequisites; `rclpy` comes from the ROS distribution, not a pip extra.

Adaptive-depth execution adjusts disclosure and reasoning to task evidence while preserving prompt-prefix cache stability. See the [OODA design](https://wangxingjun778.github.io/leapflow-web/docs/architecture/adaptive-depth/). Workflow Copilot remains a preview: predictions are computed internally; the display overlay is pending.

## Development

```bash
make setup
make test                     # lint + offline units/components + real daemon journeys
```

<details>
<summary>Focused checks and package map</summary>

```bash
make lint
make test-unit
make test-e2e                  # cassette-backed journeys and regression invariants
make test-impact BASE=origin/main
make test-live                 # real provider; requires credentials
leap-bench --help              # optional qualification integrations need their dependencies
```

| Package | Responsibility |
|---|---|
| `src/leapflow/` | Agent runtime, CLI/TUI, daemon, plugins, signals, hardware, learning, gateway, dashboard |
| `src/leapcalib/` | Calibration contracts and numerical methods; `leap-calib` |
| `src/benchmarks/` | Qualification suite; `leap-bench` |
| `src/leapspace/` | Optional AppSpace environment and evaluation |

</details>

## Troubleshooting

| Symptom | Next step |
|---|---|
| `cua-driver not found` / backend connection failure | Install the native driver and run `leap host doctor` |
| Missing LLM credentials | `leap config llm key` or `/config llm set`; confirm the configured endpoint/model |
| Accessibility denied | Grant macOS permissions in System Settings → Privacy & Security |
| Device read-only / `writable: 0` | Inspect admission and `leap hw verify`; follow the device's reported readiness gaps |
| `permit_required` | Generate the host issuer key and configure its public key on the node; see [LeapCalib](src/leapcalib/README.md) |
| Media learning cannot decode / lacks visual evidence | Check the reported source/decoder and primary multimodal-model requirements; supplement evidence without executing the task |
| Node stop timed out | Inspect the structured outcome and [node operations guide](https://wangxingjun778.github.io/leapflow-web/docs/hardware/peripheral-reference/#11-hostnode-setup-and-node-operations); physical state remains unverified |

## License

Apache 2.0 — see [LICENSE](LICENSE).

<div align="center">

**[ModelScope](https://github.com/modelscope)** · [Star](https://github.com/modelscope/leapflow/stargazers) · [Issues](https://github.com/modelscope/leapflow/issues) · [Discussions](https://github.com/modelscope/leapflow/discussions)

*LeapFlow — Learning and Evolving from Actual Practice.*

</div>
