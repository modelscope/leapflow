# LeapCalib

Calibrate a workcell's arm and cameras from the TUI, so real-hardware tasks can use
the results. Five steps; each is one copyable command or one chat request. 

## 1. Install and connect

Use the same LeapFlow revision on the host and on the node that owns the hardware.
From the repository root:

```sh
python -m pip install -e '.[leapcalib]'          # host
python -m pip install -e '.[leapcalib,vision]'   # node (arm/camera drivers are separate)
```

Host → node, in this order. Prerequisites: LeapFlow installed on both sides
(above), and the node's declarations ready (step 2). Replace the two placeholders;
everything else is a safe default.

```sh
# Host: create the signing key once. The private key stays in the host's profile;
# only the public half ever leaves the host.
leap hw permit-key
# Prints, in this order:
#   ✓ key_id: KEY_ID
#   -----BEGIN PUBLIC KEY-----
#   ...base64 lines...
#   -----END PUBLIC KEY-----
#   Key file: ~/.leapflow/profiles/default/hardware/lhp_permit_issuer.key
# Copy exactly the block from -----BEGIN to -----END (inclusive) into a new file
# host-permit.pub.pem and transfer that file to the node. Nothing else belongs in it.

# Node: serve. The port is reachable by other machines, so a token is required.
export LEAPFLOW_LHP_PERMIT_ISSUER_KEYS="$HOME/host-permit.pub.pem"
LEAPFLOW_LHP_TOKEN='YOUR_SHARED_TOKEN' leap hw serve --node-id edge01 --host 0.0.0.0
# A startup warning "permit issuer key not found" means the path is wrong and every
# arm write will be refused later; fix the path and restart.

# Host: register the node, then `leap hw list` shows its devices.
export EDGE_LHP_TOKEN='YOUR_SHARED_TOKEN'
export LEAPFLOW_FLEET_NODES='[{"node_id":"edge01","endpoint":"tcp://NODE_ADDRESS:8767","token_env":"EDGE_LHP_TOKEN"}]'
leap daemon restart && leap hw list
```

Configure the host's LLM via the [main quickstart](../../README.md#quick-start).
Why the key and token exist, loopback setups without a token, and downgrade modes:
[Advanced: trust and security](#advanced-trust-and-security).

## 2. Prepare the workcell

On the node, under `~/.leapflow/profiles/default/hardware/`: one device YAML per
device in `devices/`, and your workcell YAML in `workcells/`. Start from the
[workcell example](../leapflow/hardware/skills/workcell.py) and set actual device
IDs, arm/gripper/camera roles, `tcp` and camera frame procedures (camera parent
`flange` when wrist-mounted, `base` when fixed), measured `workspace.bootstrap_box`,
and the board's `calibration_target` dimensions. Never copy another robot's physical
limits. Then, on the node:

```sh
leap hw validate --workcells
leap hw verify YOUR_ARM_DEVICE_ID --as YOUR_OPERATOR_NAME   # every device that will move
```

If the node is already running, request a workcell reload in the TUI; editing the
YAML alone does not reload it.

## 3. Print and mount the board

On a machine with the vision extra, using the node's workcell YAML:

```sh
leap hw board --workcell /absolute/path/workcell.yaml --out calibration-board.svg
```

Print at **100% / actual size**, not fit-to-page. Measure the 100 mm ruler and a
square; mount on rigid, flat backing.

- Wrist camera: keep the board stationary in the workcell.
- Fixed camera: keep it stationary where both cameras see it. If the board can ride
  rigidly on the flange, `calib.handeye` also works.

Keep the board centered in view and the planned motion area clear.

## 4. Calibrate from the TUI

These are **chat requests**, not shell commands. Use the qualified workcell from
`hw_skill_list` (e.g. `edge01/bench`) and its camera role (e.g. `camera.wrist`).
Submit one step at a time; review each preview before approving.

| Step | What to ask | Result |
|---|---|---|
| Inspect | "List hardware and skills for YOUR_WORKCELL; describe readiness and missing calibration. Do not move." | Live status; no motion. |
| Bring up | "Run calib.bringup for YOUR_WORKCELL; show the gripper-travel preview first." | Bring-up record; opens/closes the jaws. |
| TCP | "Run calib.tcp with method=declared and offset=[X,Y,Z] mm from my measured flange-to-tool offset." | TCP transform; no motion. |
| Workspace | "Run calib.workspace with my measured x/y bounds, table_z, clearance_mm, and z_max; preview verification first." | Workspace record; visits eight corners. |
| Camera | "Run calib.handeye for YOUR_WORKCELL with camera=CAMERA_ROLE; show the complete plan before approval." | Camera transform with held-out verification. |
| Fixed camera, board stationary | "Run calib.bridge for YOUR_WORKCELL with fixed_region=[x,y,w,h] and wrist_region=[x,y,w,h]." → "Run calib.promote with frame=CAMERA_ROLE." → "Run cal.attest with frame=CAMERA_ROLE reference=camera.wrist." | Bridge → `insufficient_accuracy` → `valid` after attestation. No motion; keep board and arm still across the three runs. |

Replace placeholders with measurements; stop and measure if unknown. Keep the board
in the same mount. After any failure, inspect arm state before another run: motion
may already have occurred. The fixed-camera route needs a `calibration_bridge` block
first: [Advanced: fixed camera](#advanced-fixed-camera-with-a-stationary-board).

## 5. Use the result

Stay in the same TUI; skills resolve the persisted calibration automatically.

1. "Check YOUR_WORKCELL camera/TCP/workspace readiness and measured accuracy versus
   required limits. Do not move." Proceed only with usable frames.
2. `Run perceive.locate with camera=CAMERA_ROLE and queries=["red cup"]. Report
   base-frame coordinates without moving.` Needs a configured detector; returns
   object IDs and geometry in mm.
3. "Run grasp.propose with object=OBJECT_ID; show candidates without moving."
4. If `motion.sequence` is available: "Plan a slow pick-and-lift using the selected
   grasp's pregrasp/grasp/retreat, opening/closing the gripper as needed. Show all
   steps and guards; do not execute before approval." Approve, then request
   `hw_skill_status` and `arm.state` to inspect the outcome.

Calibration does **not** certify gripper pads, grasp success, clearance, kinematics,
or policies; resolve the chosen skill's own prerequisites. Re-observe expired
object IDs. Later, `calib.verify camera=CAMERA_ROLE` rechecks a frame with the same
board mounting; after mount, intrinsics, or TCP changes, restore the affected
calibration before precision use.

## If a step is refused

- **Board scale mismatch / missing depth:** measure or reprint the board; check its
  declaration and depth alignment.
- **Unreachable poses / poor fit:** reposition within the safe area, improve
  visibility and rigidity, follow the reported parameter advice.
- **Bridge refused (owner restarted, wrist record changed, wrist identity):**
  nothing was captured. Confirm the wrist camera is still mounted as recorded, copy
  the values the message prints into `calibration_bridge`, and govern a reload.
- **Bridge `insufficient_evidence` / `rejected`:** few corners means that camera's
  ROI or view is poor; move the arm so the wrist camera sees the whole board
  frontally, then run again. Limits are not relaxed.
- **Attest `drifted`:** usually the wrist view. Re-attest with a frontal, unoccluded
  wrist view of the whole board.
- **Unverified device / missing permit:** complete step 2 verification; for a
  missing permit, check the node's startup log for "permit issuer key not found"
  and the file content (only the PEM block). Never weaken safety or accuracy limits
  to pass.

<details>
<summary>Advanced: trust and security</summary>

Three settings connect the host to a remote node; only the first is optional.

| Setting | Question it answers | When |
|---|---|---|
| Shared token (`LEAPFLOW_LHP_TOKEN`) | Who may connect at all | Whenever other machines can reach the port. Omit it only for loopback (same machine or an SSH tunnel): `leap hw serve --node-id edge01`. |
| Permit issuer key | Is this command a plan the host actually approved? Signed, one-shot, bound to the plan digest. | Always, under the default `permit_required` write mode. The node refuses arm writes without it. |
| Device verification (`leap hw verify --as`, step 2) | Has a person confirmed this declaration matches the real hardware? | Before any write; reads work without it. |

The token is read from an env var (`token_env`), never pasted into settings; omit
`token_env` when the node uses none. `--write-mode trusted_v1` (token-only writes)
and `observe_only` are labelled downgrades for isolated benches, not shortcuts. A
token only admits connections; motion always needs an approved plan.

</details>

<details>
<summary>Advanced: fixed camera with a stationary board</summary>

Declare `calibration_bridge` in the workcell YAML: `fixed_role`, `wrist_role`,
`target_id`, `stationary_epoch`, the wrist camera's `wrist_record_digest` /
`wrist_verification_digest`, `freshness` (`node_session_id`, `mount_digest`,
`source_profile_digest`, `confirmation_id`), `budget`, `min_pose_gap_px`,
`tolerance_ms`, `attempts`, `training`, `holdout`
([BridgePolicy](../leapflow/hardware/calibration/bridge_policy.py) validates the
exact field set). The digests and current session id are printed by the bridge
refusals, so a first declaration may use placeholders and be completed from its
preview.

ROIs are `[x, y, width, height]` pixels and must contain every corner each camera
detects; the result reports corners, reprojection, and pose gap per camera per
capture. `calib.bridge` scores the candidate on held-out pairs (`numerical_pass`
means every bound is inside the declared budget); `calib.promote` installs it as
`insufficient_accuracy` because that bound is tens of millimetres; `calib.attest`
measures it against the verified wrist camera and, on a pass, the frame becomes
`valid`. The attestation compares the board pose both cameras imply in the base
frame, so the wrist camera must see the whole board frontally; an oblique or
occluded wrist view fails even when the fixed camera is fine.

A board-free `calib.screws` estimate moves the arm and gives no accuracy bound; it
is usable only after `calib.attest` passes against a verified camera.

</details>

<details>
<summary>Advanced: what is stored and how tasks use it</summary>

Versioned records live in the node profile's `db/instrument.duckdb`, keyed by
workcell/procedure: `tcp`, `workspace`, `camera.<role>` (transform, intrinsics,
target mount, training poses, fit residuals) and its `.verify` / `.attestation`
checks (p95/RMS/max errors against the exact version). `hw_skill_list` reports each
frame as `valid`, `insufficient_accuracy`, or `drifted`; only valid frames resolve
transforms for `perceive.locate` and grasp skills. Freshness follows `depends_on`:
a changed TCP or intrinsics marks dependents stale. No manual matrix import or
`result.json` export is needed.

</details>

<details>
<summary>Advanced: offline estimates with <code>leap-calib</code></summary>

`leap-calib` is a compute-only CLI: it never captures hardware, moves robots, or
activates results. Internals use meters/radians; LeapFlow skills use
millimeters/degrees. For an **existing, integrity-checked evidence bundle** produced
by an adapter:

```sh
leap-calib inspect bundle.json
leap-calib replay bundle.json --only-accepted
leap-calib estimate bundle.json --method metric_motion.v1 \
  --request request.json --output candidate.json
```

`estimate` writes `candidate.json`: digest, supported/retained parameters, holdout
predictions, and limitations. Supply `request.json` with the actual mounting `prior`
(`rotation`, `translation_m`, `parent`, `child`), optionally
`prior_uncertainty`/`config`; see the [bundle contract](validation/bundle.py) and
[method options](estimation/handeye.py). `shadow`/`budget` are also compute-only;
`leap-calib COMMAND --help`.

</details>

<details>
<summary>Advanced: board-free node experiments (shadow-only)</summary>

On the node before startup, run
`leap config set hardware.calibration_worker_enabled true`. Declare
`calibration_acquisition`, `calibration_reference`, and, for motion collection,
`calibration_motion`. Use [governed skills](../leapflow/hardware/skills/builtin/governed_calibration.py):

- `calib.collect`: pixel ROI `[x,y,width,height]` and frame count → stationary
  private captures/digests. `calib.align_reference` registers a task-local scene.
- `calib.collect_poses`: approved raw-joint poses, campaign reference, and
  clearance evidence → paired captures; moves and stays at the final pose.
- `calib.assess_motion`: acquisition pairs, predeclared training/holdout split,
  mount identity, and prior → shadow candidate/assessment; no motion or activation.

Raw captures expire in the private node cache; indices/assessments persist in
`instrument.duckdb`. Numerical success does not install a usable frame or replace
steps 3–5, and never copy a shadow candidate into active records.

</details>

Declaration and refusal semantics: [operator guide](https://wangxingjun778.github.io/leapflow-web/docs/hardware/readiness-reference/#8-calibration-quickstart-operator).
