# LeapFlow

**Everything is a signal**

LeapFlow is a signal-driven, self-evolving agent framework. Virtual signals (IM apps, OS events, web) and physical signals (robot arms, depth cameras, scientific instruments, IoT) flow through one pipeline into observation → learning → decision-control loops. Knowledge compounds across episodes: skills, device trust, and environment understanding accumulate — the agent gets smarter the more you use it.

---

### News

- **v0.6.0** — Benchmark qualification suite (36 scenarios, 12 external integrations), governed hardware degradation coordinator, failure fingerprints, CUA window-target contract, adaptive context retention.
- **v0.5.0** — LeapRobot: governed robot control, local/remote VLA inference, real-time servo, teleoperation + episode export; hc.v1 descriptors, robot-arm & ROS 2 transports.
- **v0.4.0** — Engine decomposition (6 delegates, 5 sub-packages), BM25 progressive tool disclosure, PCD prefix-commitment, cache-hit telemetry, skill curator, scheduler productization.

<details>
<summary>Previous releases</summary>

- **v0.3.0** — Event-sourced self-evolution pipeline, `leap evolve` CLI, LeapBoard evolution & causal views.
- **v0.2.0** — Teacher/student world-model self-evolution, Hardware Context Protocol (hc.v0), 8 generic hardware tools, LeapBoard hardware lens, device preview pipeline.
- **v0.1.1** — DeepSeek Harness plugin compatibility, restricted Node.js bridge, component-aware verdicts.
- **v0.1.0** — First-class plugin subsystem: adaptive evolution, marketplace (Ed25519 signing), sandbox isolation, Gateway adapter registry.
- **v0.0.9** — Real-time signal pipeline, TUI thinking display, cross-session history, long-task convergence hardening.
- **v0.0.8** — Cross-platform Windows support (DaemonTransport), journey test layer with cassette-backed CI.
- **v0.0.7** — 1M-class context windows, self-calibrating token estimator, concurrent-TUI session isolation.

</details>

---

## Quick Start

**1. Install**

```bash
pip install leapflow
```

<details>
<summary>From source</summary>

```bash
git clone https://github.com/modelscope/leapflow.git && cd leapflow
uv sync --all-extras --no-extra leapspace
```

</details>

**2. Configure LLM** — launch the TUI and set your provider (key goes to the local secret vault, never plaintext):

```bash
leap
```

```text
/config llm set --base-url https://api.deepseek.com \
  --model deepseek-flash --api-key sk-...
```

Any OpenAI-compatible endpoint works — DashScope, OpenAI, DeepSeek, Anthropic, etc.

<details>
<summary>Shell / CI</summary>

```bash
leap config llm set \
  --base-url https://api.openai.com/v1 \
  --model gpt-6.1-sol \
  --ask-api-key
```

</details>

**3. Go**

```bash
leap                          # interactive TUI
leap "summarize this repo"    # one-shot
leap --mock-host              # no native execution backend
```

Have hardware? See [Physical AI](#physical-ai).

---

## Features

### Coding Tools

Locate → read → edit → verify code, out of the box:

| Tool | What it does |
|---|---|
| `repo_map` | Project orientation — languages, structure, entry points |
| `code_search` | Regex search (ripgrep) |
| `edit_file` | Anchored search-replace or unified diff — rejects ambiguous edits |
| `code_intel` | Document symbols (Python AST) |
| `git_query` / `git_write` | Structured git operations |
| `test_run` / `lint_check` | Auto-detect and run test / lint suites |
| `web_fetch` | Fetch pages and JSON APIs — read-only, cached, retried |
| `terminal_session` | Persistent shell sessions (opt-in) |

### Teach & Learn

Show LeapFlow how a task is done — by demonstrating it on your desktop, by importing a recording, or with a robot — and it distills the demonstration into a reusable skill. Skills earn autonomy through observed success:
`DRAFT → CANDIDATE → VERIFIED → PRODUCTION`.

**Record what you do** (TUI or CLI, same result):

```bash
leap teach "open Safari and bookmark this page"
```

```text
❯ /teach open Safari and bookmark this page
Teaching started — session 3f2a…
Commands: /teach stop │ /teach discard │ /teach pause │ /teach resume │ /teach skip [n] │ /annotate <text>

❯ /annotate switch to reader view first      # optional hints while recording
❯ /teach stop
Recording stopped — 14 steps, 96.3s
Distillation started in background.
```

**Learn from a video or recording** — point at a file or URL, add a goal so the draft is grounded:

```text
❯ /teach import ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

```bash
leap teach --from-video ./demo/organize-inbox.mp4 --goal "sort inbox into project folders"
```

Both produce a portable draft (`SKILL.md` + `task.json`) you can review before anything runs:

```text
❯ /skill                         # list skills, drafts included
❯ /skill show organize-inbox      # read the draft and its gaps
❯ /skill review                   # pending refinements, one at a time
❯ /skill approve <suggestion_id>  # accept exactly what you reviewed
```

<details>
<summary>Evolve from execution evidence</summary>

Every action leaves execution evidence behind. `leap evolve` seals one finished session and hands its evidence to the durable teacher, which proposes skill refinements when it finds a reproducible gap. Proposals still go through review, approval and trust before anything changes — nothing runs on its own.

```bash
leap evolve --session <session_id> --reason manual --wait      # finalize now, wait for grading
leap board evolution                                        # watch durable progress
```

Proposals require self-evolution to be enabled; grading runs either way:

```bash
leap config set evolution.enabled true
```

</details>

Full option reference: [Learn & Evolve reference](#learn--evolve-reference).

### LeapBoard

```text
/board                  # session analysis (default)
/board finance          # finance lens
/board templates add ./custom.yaml
```

Real-time monitoring dashboard with Server-Driven UI. Bring your own YAML template — one file, zero code.

### Gateway

```text
❯ connect to Telegram
```

Turn any IM channel (Feishu, DingTalk, Telegram, Slack, …) into a signal boundary. Inbound events are classified, filtered, and routed; each chat gets an isolated session. Setup is conversational — no config files to edit.

### Physical AI

LeapFlow bridges LLM intelligence and real-world hardware through a **three-layer protocol stack** and a **layered control hierarchy**:

```
  LHP Fabric          cross-node data plane (JSON Lines)
  ────────────────    inventory · reads · writes · halts · permits · fleet
  HCP                 per-device contract
  ────────────────    6-method transport: open / close / read / write / probe / halt
  Southbound          transport plugins
  ────────────────    ROS2 · Piper · Feetech · RealSense · model service · MCP · media …
```

```
  System-2  (LLM)     0.2–1 Hz     task planning → node skill (plan → approve → run)
                          ↓
  System-1.5 (skills) 5–30 Hz      perceive · grasp · policy.run (VLA action chunks)
                          ↓
  System-1  (servo)   100–1000 Hz  PID / impedance — never crosses the fabric
                          ↓
                      actuators     escalation flows back up ↑
```

The host sends **goals**; the node decomposes them locally. A skill is planned on the node, approved once by its plan digest, then executed next to the device with a run-scoped permit — so a 1 kHz servo loop and a 30 Hz policy stream stay safe regardless of network latency.

**Protocol once, devices for free** — new device = one YAML on the node; new protocol = one transport plugin; new node = one fleet entry.

<details>
<summary>Hardware tools</summary>

| Group | Tools | Risk |
|---|---|---|
| Inspect | `hw_list` · `hw_describe` · `hw_read` · `hw_status` | read-only |
| Act | `hw_configure` · `hw_actuate` · `hw_dispense` · `hw_batch_actuate` | approval-gated |
| Safety | `hw_estop` | no approval — node-local; holds in place, reports `stop_effect` / `stop_verified` |
| Control | `hw_control_start` · `hw_control_stop` · `hw_control_status` | leased deadman |
| Fleet | `hw_fleet_status` · `hw_fleet_discover` · `hw_fleet_reconnect` · `hw_fleet_halt_all` | multi-node; unreachable nodes auto-retry |
| Skills | `hw_skill_list` · `hw_skill_run` · `hw_skill_status` · `hw_skill_stop` | plan-digest approval, node-local |
| Data | `hw_skill_label` | labels a recorded episode's outcome |

</details>

<details>
<summary>Governance</summary>

- **Admission before visibility** — unverified or halt-less devices are demoted to read-only.
- **Signed execution permits** — Ed25519, single-use, nonce-protected, TTL-limited; node verifies and still re-runs local safety.
- **Halt never waits** — node-local, bypasses approval and network.
- **Progressive trust** — autonomy earned per device/action on verified success, lost on failure.

</details>

<details>
<summary>Bundled physical-AI stack</summary>

- **Robot arms** (`leapflow.robot`) — LeRobot-derived: serial bus (Feetech), teleop, camera capture, episode export, policy registry (`vla_local` / `position_control`).
- **Node skills** — calibration (`calib.*`), perception (`perceive.locate`), grasp proposals (`grasp.propose`), model-written motion programs (`motion.sequence`), and learned policies (`policy.run`) run on the node behind the same gate chain; with an episodes directory configured, every actuating run is recorded as a training episode.
- **Models as devices** — a policy or perception server (`model_service` transport) appears as an HCP device. Existing declarations retain HTTP; explicit `backend: provider` uses an owner-injected standard provider and requires managed deployment qualification. Inference never moves anything — only a skill's gated motion writes to actuators.
- **Depth cameras** — RealSense integration; frames as governed binary channels.
- **ROS2** — sidecar transport over Unix socket; topics/services/actions map into HCP.

</details>

<details>
<summary>Deployment modes</summary>

| Mode | Description |
|------|-------------|
| **Host only** | Edge node has no LeapFlow runtime. |
| **Host + node** | Host agent + edge `leap hw serve` (recommended). |
| **Node only** | Edge node operates independently. |

**Host + node setup:**

```bash
# Edge node
pip install leapflow
openssl rand -hex 24 > ~/.leapflow/.lhp-token && chmod 600 ~/.leapflow/.lhp-token
LEAPFLOW_LHP_TOKEN="$(cat ~/.leapflow/.lhp-token)" \
  leap hw serve --node-id edge01 --host 0.0.0.0 --port 8767 \
    --log-file ~/.leapflow/logs/lhp-node.log   # size-rotated; config hardware.node_log_*

# Host
export EDGE_LHP_TOKEN='paste-the-token-here'
export LEAPFLOW_FLEET_NODES='[{"node_id":"edge01","endpoint":"tcp://<ip>:8767","token_env":"EDGE_LHP_TOKEN"}]'
leap daemon restart && leap hw list
```

**Stop the edge node** (run on the node, with the same user and profile):

```bash
leap hw stop                         # stop the sole local node and its workers
leap hw stop --node-id edge01         # select a node if several are running
leap hw stop --timeout 60 --json      # wait longer; structured outcome
```

`stop` uses the owning systemd user unit when present, preventing its restart
policy from immediately relaunching the node; otherwise it sends SIGTERM to the
identified `serve` process. It waits for the node and observed workers to exit.
Repeated stops return `not_running`; ambiguous targets are refused. Discovery is
local and profile-scoped, and the host daemon/TUI and unrelated services remain
running. On Linux, legacy nodes without lifecycle records can also be discovered;
on macOS, the node must have been started by a version that writes these records.
A timeout returns failure without sending SIGKILL. A systemd unit can independently
force termination at its own `TimeoutStopSec`; an abnormal unit result is reported
as unclean, not as a successful graceful stop.

Stopping the service is **not hardware power-off or a parking operation**:
- Graceful shutdown cancels runs/leases, attempts declared actuator halts, and
  releases camera streams, previews, and device connections.
- Piper halt attempts a powered hold-in-place; closing CAN sends no disable,
  reset, parking move, or gripper-open command. An enabled arm may remain energized
  and a gripper may retain its last command. Actual posture, holding torque, and
  object retention after disconnect are **not verified**; other hardware follows
  its driver's and firmware's shutdown behavior.
- Node-side monitoring/deadman and host remote control/estop through this node are
  unavailable after exit. Keep the hardware attended and follow its physical safety
  procedures. Host fleet health changes on its configured heartbeat schedule.

The command prints these consequences and distinguishes cleanup completion from
physical verification (`hardware_state_verified: false`). For a supervised node,
resume with `systemctl --user start <owning-unit>`; otherwise reuse the original
`leap hw serve ...` command. Stopping a unit does not disable its boot activation.

</details>

<details>
<summary>Device onboarding</summary>

```bash
leap hw init my_sensor          # generate hc.v1 template
leap hw validate my_sensor      # parse + check
leap hw probe my_sensor         # connectivity test
leap hw verify my_sensor --as operator   # digest-bound verification
leap hw permit-key              # Ed25519 keypair for permits
```

Camera and arm calibration from the TUI (`calib.*` skills, versioned records, and how
later tasks consume them): [LeapCalib quickstart](src/leapcalib/README.md).

</details>

---

## Architecture

### Everything is a Signal

```
  Virtual                              Physical
  IM · OS · clipboard · web            arms · cameras · instruments · IoT
          │                                    │
          └──────────────┬─────────────────────┘
                         ▼
              ┌─────────────────────┐
              │  Unified Pipeline   │
              │  normalize → gate → │
              │  dedup → memory →   │
              │  causal fusion      │
              └────────┬────────────┘
                       ▼
              ┌─────────────────────┐
              │  OODA Engine        │
              │  Observe → Orient → │
              │  Decide → Act       │
              └─────────────────────┘
```

Three nested loops on the pipeline:

| Loop | Scope | Example |
|------|-------|---------|
| **Decision** | per turn | Depth adapts to task difficulty; bounded frames compose |
| **Learning** | per outcome | World-model verdicts, skill distillation, trust accrual |
| **Evolution** | per environment delta | Typed capability requirements → resolution before acquisition |

### Everything is a Plugin

Every capability arrives behind a `typing.Protocol` (`@runtime_checkable`). One lifecycle applies to all: reversible registration, fiber state machine, hot-reload, trust ledger.

| Protocol | Role |
|----------|------|
| `ToolPlugin` | Expose tools to the LLM |
| `GatewayAdapterPlugin` | IM platform adapter |
| `LLMProviderPlugin` | LLM inference backend |
| `SignalSource` / `ActiveSignalSource` | Signal sources |
| `HardwareTransport` | Southbound device protocol (entry point) |
| `InferenceStrategy` | VLA / policy inference (entry point) |
| `CVProcessor` | Computer-vision processor |

---

## Reference

### TUI Commands

| Command | Description |
|---------|-------------|
| `/teach` | Learn from a video or recording, or start live teaching |
| `/skill` | List, review and approve skills and drafts |
| `/status` | Runtime and backend status |
| `/tool` | Inspect available tools |
| `/config` | View or update settings (tab-completion) |
| `/model` | Show or switch the active model |
| `/usage` | Context and token usage |
| `/board` | Open the monitoring dashboard |
| `/gateway` | Platform connection status |
| `/orient` | Layered orientation and re-entries |

### Learn & Evolve Reference

<details>
<summary>Full command reference</summary>

**Learn from media** — `/teach import <path-or-url>` (TUI) or `leap teach --from-video <path-or-url>` (CLI, repeatable). The same source can be a local file or an HTTP(S) URL. Options:

| Option | Meaning |
|---|---|
| `--goal <text>` | What the demonstration shows; grounds the draft's task intent |
| `--skill <name>` | Refine an existing skill or name a new draft |
| `--workcell <node/cell>` | Align the draft against a specific workcell (advisory) |
| `--accept-partial` | Publish the draft even if incomplete; its gaps are listed (default) |
| `--trajectory <id>` | Re-learn from a retained teleop trajectory (TUI only) |

Limits (overridable via the JSON object `LEAPFLOW_LEARNING_MEDIA_IMPORT`): at most `max_sources` 4 sources, `max_bytes` 512 MiB and `max_duration_s` 600 s each. Drafts land in `<profile>/skills/<name>/` as a `SKILL.md` + `task.json` pair bound by digest.

**Live teaching** — `/teach start [goal]` or `leap teach "<goal>"`. While recording:

| Command | Effect |
|---|---|
| `/teach stop` | Stop and distill into a draft |
| `/teach pause` / `/teach resume` | Pause / resume capture |
| `/teach discard` | Drop the recording without distilling |
| `/teach skip [n]` | Mark the last *n* steps as noise (default 1) |
| `/annotate <text>` | Attach a hint to the current step |
| `/teach status` | Steps captured, or distillation progress |

Robot teaching adds physical modes (see [Physical AI](#physical-ai)):

```text
❯ /teach start "pick and place" --mode=teleop --leader=leader_arm --follower=follower_arm
❯ /teach start "pick and place" --mode=kinesthetic --device=follower_arm
```

A stopped physical session returns a `trajectory_id`; `leap relearn <trajectory_id>` re-processes it later.

**Evolve from evidence** — `leap evolve --session <id> [--reason <label>] [--wait [--timeout <s>]] [--json]`. Requires a running `leapd` (it owns the event store). `--wait` blocks until the teacher job reaches a terminal state (default timeout 180 s); `--json` emits machine-readable output. Progress: `leap board evolution`.

**Config**

| Key | Default | Meaning |
|---|---|---|
| `evolution.enabled` | `false` | Allow teacher output to become capability proposals. Grading always runs. |
| `LEAPFLOW_LEARNING_MEDIA_IMPORT` | 4 sources · 512 MiB · 600 s each | Media import limits (JSON) |
| `robot.episode_export_dir` | unset | Export stopped teleop trajectories as training episodes |

</details>

### Safety

| Action | Behavior |
|--------|----------|
| Safe shell (`ls`, `git status`) | Auto-execute |
| Dangerous shell (`sudo`, `rm -r`) | Approval prompt — **[a]lways** for session |
| Destructive (`rm -rf /`, `mkfs`) | Always blocked |
| File writes (safe types) | Auto-approve |
| Hardware actuation | Approval-gated; `hw_estop` always allowed |

### Configuration

```bash
leap config list                  # all settings
leap config set memory.working_max_tokens 12000
```

Inside the TUI: `/config list`, `/config set …` — hot-reloads the active session.

#### Optional read-only model specialists

An already supported model needs one declaration, not a Python integration per model.
In TUI chat, ask: "Connect a read-only decision specialist named chooser at
http://127.0.0.1:8080/v1 using the OpenAI provider and model your-served-model.
It processes data locally. Keep my chat model unchanged, show the proposal, and ask before saving."
The general `config_model_service` tool is discoverable even with an empty specialist catalog.
It offers `show`, `set`, `enable`, `disable`, `unset`, and `check`; mutations require the originating turn's
ordinary configuration approval and a denial is terminal. No managed-file editing is needed.
Checks are local-only unless you explicitly supply a bounded inline text fixture.
Catalog writes are serialized across processes and preserve unrelated IDs/settings.

For CLI or `/config` onboarding, serve it with a registered OpenAI-compatible or
Anthropic provider, then save a declaration such as `specialist.yaml`:

```yaml
schema_version: 1
provider: openai
base_url: http://localhost:8080/v1
model: your-served-model
task: decision
auth: {mode: none}
output: json_text
processing_location: unknown
limits:
  deadline_s: 5
  attempts: 1
  max_inflight: 1
  max_queue: 0
```

```bash
leap config llm services set chooser --file specialist.yaml
leap config llm services show chooser
leap config llm services check chooser
leap config llm services disable chooser
leap config llm services enable chooser
leap config llm services permissions chooser
leap config llm services revoke chooser
```

These commands manage the active profile's `llm.services`; workspace overrides are not
accepted. `set` atomically upserts one ID. `show` and `check` above are local-only and do
not probe an endpoint. In the TUI, use the same arguments after `/config`.
Each declaration has one strict boolean `enabled` field (omitted means `true`).
`disable` preserves the declaration and tool discovery but refuses new calls and revokes
prior handles; re-enabling cannot deliver their late results. It does not stop external
serving processes or change primary chat. Configured, enabled, provider-available, and
usable status are reported separately. A saved toggle is effective only after runtime
publication succeeds; other processes observe it through their existing reload paths.
For authentication, use `auth: {mode: secret, ref: secret://profile/models/chooser}` with
an existing vault entry, never a token in the declaration. Non-loopback endpoints also
require `allow_remote: true` and normal egress approval.

To explicitly exercise an endpoint, save this bounded synthetic fixture as `case.json`
in the active workspace:

```json
{"schema_version":1,"artifact_scope":"synthetic","input":{"goal":"Choose one candidate","candidates":[{"id":"a","description":"Eligible option"}]},"expected":{"properties":{"selected_id":{"enum":["a"]}}}}
```

```bash
leap config llm services check chooser --case case.json
leap config llm services unset chooser
```

A fixture check uses ordinary file/egress approvals, reports staged validation, and never
captures live data or executes actions. Its success establishes only the tested API/schema
subset, not native-head parity, identity provenance, embodiment safety, or latency readiness.
`model_describe` exposes cached availability and task schemas; `model_query` returns
read-only grounding/grasp results or advisory decisions, hypothetical predictions, and
retrospective teacher assessments. Artifacts are caller-owned session cache IDs, never
paths, URLs, or inline base64. Generated calls never execute, scores are not automatically
calibrated, and physical policy use remains behind `hw_skill_*` / `policy.run`.

For specialist-only camera analysis, explicitly request a fresh passive `perceive.snapshot`
through `hw_skill_run` with `export_evidence: true`. This requires the existing workcell
`share_frames` and host `hardware.share_frames` switches plus separate transient-retention
consent. The result exposes opaque session artifact IDs, not an image attachment to the
primary chat model. Call `model_query` directly; runtime prompts for service consent when needed.
A declared-local, loopback-only service shares one consent for text and caller-owned evidence.
Known remote services keep text and evidence consent distinct; SSH loopback forwarding does not
make processing local. Always allow remembers the exact declaration and resolved destination;
Once and Session remain narrower. Unknown-location evidence is refused. Inspect or revoke model
consent with `leap config llm services permissions [SERVICE_ID]` / `revoke SERVICE_ID`, or the
matching `/config llm services` commands. Revocation asks again without stopping or disabling services.
Ordinary snapshots remain volatile; export is off by default and adds no capture driver or motion.

`hardware.snapshot_evidence` configures retention bounds: at most 300 seconds (also capped
by native remaining validity), 64 MiB per session, and 1 MiB per JPEG/PNG/WebP frame.
Artifacts are private, sensitive, non-syncable, checksum-bound, and inaccessible from another
workspace/session. Full quota refuses new artifacts without eviction. Expiry, runtime restart,
and canceled writes cannot renew artifact authority. Sink shutdown removes retained content;
cancellation returns without waiting for disk writes, whose late content is cleaned up.

Localhost does not prove local processing: a proxy may relay to a cloud service. Unknown
locality refuses sensitive media/evidence. Native VLA/WAM requires the real processor/head
and output decoder on the serving side plus separately approved deployment/native/embodiment
evidence; a client codec cannot add an unsupported native head. No serving-engine launch,
download, deployment, or live/physical qualification is automated here. See the
[plugin integration guide](docs/plugins/third_party_plugin_development.md#structured-model-services)
and [lifecycle contract](docs/plugins/plugin_lifecycle_management.md#specialist-service-lifecycle).

<details>
<summary>Common keys</summary>

| Key | Default | Description |
|-----|---------|-------------|
| `llm.model` | — | Primary model |
| `llm.base_url` | — | OpenAI-compatible endpoint |
| `llm.services` | `{}` | Profile-only optional structured specialist declarations |
| `llm.context_length` | `1000000` | Runtime context budget shown in the TUI status bar |
| `llm.max_output_tokens` | `8192` | Explicit response allowance, including generated reasoning; per-call service caps take precedence |
| `memory.working_max_tokens` | `12000` | Working memory budget |
| `tools.terminal_session_enabled` | `false` | Persistent terminal sessions |
| `dashboard.enabled` | `true` | LeapBoard |
| `evolution.enabled` | `false` | Self-evolution |

</details>

---

## Advanced

<details>
<summary><strong>Self-Evolution</strong></summary>

Disabled by default. When enabled, LeapFlow observes environment deltas and evolves its plugin composition under governance:

```bash
leap config set evolution.enabled true
```

Pipeline: observation → adaptation verdict → capability gap → resolution-first check → proposal → LLM code generation → multi-stage validation → dual approval → install at DRAFT trust → progressive accrual.

Even when disabled, the world model still produces verdicts and distils knowledge. See [`docs/world_model_plugin_harness_evolution.md`](docs/world_model_plugin_harness_evolution.md).

</details>

<details>
<summary><strong>Plugin Self-Management</strong></summary>

The agent manages its own plugins at runtime: `plugin_list`, `plugin_generate`, `plugin_install`, `plugin_reload`, `plugin_disable`, `plugin_remove`, `plugin_rollback`.

All mutations require HIGH-risk approval. Trust: `DRAFT → CANDIDATE → VERIFIED → PRODUCTION`. Untrusted plugins run sandboxed (subprocess JSON-RPC). Marketplace plugins are Ed25519-signature verified.

</details>

<details>
<summary><strong>Adaptive-Depth Execution</strong></summary>

The agent loop adapts depth to task difficulty. Hard tasks earn wider budgets; recursive subagents run isolated OODA frames.

Config: `agent.subagent_full_loop`, `agent.reentry_enabled`, `agent.calibration_enabled`. Inspect with `/orient`. Design doc: [`docs/design/adaptive_depth_ooda.md`](docs/design/adaptive_depth_ooda.md).

</details>

<details>
<summary><strong>Workflow Copilot (Preview)</strong></summary>

Multi-tier next-action predictor: L0 hash match (<1ms) → L1 n-gram (<5ms) → L2 embedding (<50ms) → L3 LLM+RAG (200–2000ms). Display overlay pending; predictions are computed and cached internally.

</details>

<details>
<summary><strong>Native Execution Backend (macOS)</strong></summary>

For desktop perception — screen capture, accessibility tree, input injection:

```bash
brew install trycua/tap/cua-driver && leap host doctor
```

Without this, use `--mock-host`.

</details>

<details>
<summary><strong>Multi-Profile</strong></summary>

```bash
LEAPFLOW_PROFILE=work leap
```

Each profile owns its own daemon, config, credentials, and databases under `~/.leapflow/profiles/<name>/`.

</details>

<details>
<summary><strong>Custom Gateway Platform</strong></summary>

Drop a YAML manifest in `~/.leapflow/profiles/<profile>/gateway/manifests/`, implement the adapter Protocol (`connect`, `send`, `disconnect`), and say *"connect to my_platform"* in the TUI.

</details>

<details>
<summary><strong>CLI Reference</strong></summary>

| Command | Description |
|---------|-------------|
| `leap` | Interactive TUI |
| `leap "question"` | One-shot chat |
| `leap teach [goal]` | Record and distill a skill |
| `leap run [prompt]` | Execute a matched skill |
| `leap skills list\|show\|export\|import` | Skill library |
| `leap evolve` | Run the learning boundary |
| `leap board` | LeapBoard dashboard |
| `leap board status\|stop [--all]` | List / stop LeapBoard web servers (incl. orphans) |
| `leap hw list\|serve\|verify\|estop\|…` | Hardware / LHP node |
| `leap daemon start\|stop\|restart\|status` | Manage leapd |
| `leap config list\|set\|show` | Configuration |
| `leap host doctor` | Execution backend check |

Flags: `--mock-host`, `--thinking`

</details>

---

## Development

```bash
make setup && make test && make lint
```

<details>
<summary>More</summary>

```bash
make test-unit              # mock layer, parallel
make test-e2e               # real journeys
make test-impact BASE=origin/main
make test-live              # real provider (needs API key)
```

```
src/leapflow/
├── cli/              ├── engine/           ├── hardware/
├── robot/            ├── tools/            ├── plugins/
├── llm/              ├── memory/           ├── perception/
├── signal_fusion/    ├── causal/           ├── world_model/
├── evolution/        ├── learning/         ├── skills/
├── copilot/          ├── monitor/          ├── dashboard/
├── gateway/          ├── platform/         ├── security/
├── daemon/           ├── scheduler/        ├── domain/
├── storage/          ├── recording/        └── analysis/
```

</details>

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `cua-driver not found` | `brew install trycua/tap/cua-driver` |
| `MCP connection failed` | `leap host doctor` |
| `LLM API key is empty` | `/config llm set --api-key …` |
| Accessibility denied | System Settings → Privacy & Security → grant |
| Device `writable: 0` | `leap hw verify` — unverified devices are read-only |
| `permit_required` | `leap hw permit-key` and configure issuer keys |

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

<div align="center">

**[ModelScope](https://github.com/modelscope)** · [Star](https://github.com/modelscope/leapflow/stargazers) · [Issues](https://github.com/modelscope/leapflow/issues) · [Discussions](https://github.com/modelscope/leapflow/discussions)

*LeapFlow — Learning and Evolving from Actual Practice.*

</div>
