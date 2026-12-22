# LeapFlow on Real Hardware

[简体中文](leapflow-on-real-hardware.zh.md) · **English**

This blog records LeapFlow experiments on real hardware, one workcell at a time. Each hardware topology has its own setup, observations, and limits on what the results establish.

## Piper X workcell: Pick-and-place, learning by demonstration, and handwriting

“Pick up the apple without damaging it, lift it 10 cm, then put it back where it was.” For a person, that’s one instruction. For a robot arm, it leaves several questions open: Where is the apple? Is it actually held once the gripper closes? After putting it down, what evidence shows the task is done?

The arm performs **pick-and-place** in the first three experiments. The apple run shows how a general-purpose model sequences actions. The gum-box run gives local action selection to a specialist. The third experiment is about drafting a skill from video, but the trial on the arm is still pick-and-place: lift the box, hold it up for display, and put it back.

Handwriting belongs to a different task family: **Long-Horizon Contact-Rich Tasks**. The challenge is not simply that it takes longer. In these pick-and-place runs, the key checks are whether the object is held and where it ends up after release. Writing also requires tracing each stroke with the tip in contact with the page, lifting it between strokes, and retracing where the pen leaves too little ink. Reaching the intended pose does not tell you whether the stroke is complete; check the page. These are differences in task demands, not measurements of difficulty or comparisons of model performance.

### Experimental setup

| Component | Role in the workcell |
| --- | --- |
| Piper X with a parallel gripper | Executes pick-and-place and pen motions; reports joint and end-effector state |
| RealSense D435iF / D405 | Provide a wide view of the tabletop and a close-up from the wrist |
| Jetson Orin NX | Edge compute node |
| LeapFlow | Coordinates observations, model decisions, plan approval, and hardware skill execution; exposes device state in LeapBoard |

Playback-speed labels are retained. The footage shows the sequence of actions and interactions; it does not measure latency, accuracy, or repeatability. On GitHub, select the animated preview or “Full MP4” to open the recording file. The preview is only an excerpt.

<a name="demo-apple"></a>

### Experiment 1: Perception and control in the physical world with a general-purpose LLM

<table>
<tr><td align="center">
<video src="piper-x/videos/01-apple-pick-and-place.mp4" poster="piper-x/images/apple.png" width="720" height="405" controls muted playsinline preload="none" aria-label="Apple pick-and-place and TUI trace">
<a href="piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/apple.png"><img src="piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="Play apple pick-and-place: robot on the left, LeapFlow TUI on the right"></picture></a>
</video>
</td></tr>
<tr><td><strong>Fig. 1</strong> · Apple pick-and-place and TUI trace<br><sub>Robot footage at 1×, TUI at 4× · <a href="piper-x/videos/01-apple-pick-and-place.mp4">▶ Full MP4</a></sub></td></tr>
</table>

In this run, DeepSeek-V4.1-Flash-1214 (shown as `deepseek-flash` in the interface) broke down the goal, initiated actions through LeapFlow hardware skills, and checked feedback. Servo control stayed on the device side. The footage shows the gripper approaching, grasping, lifting, and returning the apple. The TUI on the right shows tool calls and feedback checks between actions.

There are visible pauses between subtasks. Planning a step at a time lets the model check the previous result before acting again, but adds a decision round between actions. The two views play at different speeds, so the clip cannot attribute individual pauses to observation, inference, or execution. **The 10 cm lift was a target, not a measurement.** Grip force, placement error, and damage also require independent checks.

<a name="demo-gum-box"></a>

### Experiment 2: Using a multimodal decision model for local action selection

<table>
<tr><td align="center">
<video src="piper-x/videos/02-gum-box-with-decision-model.mp4" poster="piper-x/images/gum-box.png" width="720" height="405" controls muted playsinline preload="none" aria-label="Moving a gum box away from an orange">
<a href="piper-x/videos/02-gum-box-with-decision-model.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/gum-box.png"><img src="piper-x/images/02-gum-box-with-decision-model-preview.webp" width="720" alt="Play gum-box relocation: Piper X grasps the blue box beside an orange"></picture></a>
</video>
</td></tr>
<tr><td><strong>Fig. 2</strong> · Moving the gum box away from the orange<br><sub>Robot footage at 1× · <a href="piper-x/videos/02-gum-box-with-decision-model.mp4">▶ Full MP4</a></sub></td></tr>
</table>

“Away from the orange” sets the goal; what the cameras see determines how to act. `deepseek-flash` interprets the goal and coordinates the task. Decision 3.0 Nano, served by vLLM, uses the scene and wrist views to choose among candidate action sequences. The device side executes the approved plan and checks the result with a fresh observation. Watch which object the gripper picks and where the box ends up after release.

This run shows that task planning and local decision-making can be separated. It does not show how much time that saves. The two pick-and-place runs used different objects and goals, with no same-task baseline or timing by stage. Clip length is not a measure of speedup.

<a name="demo-teach"></a>

### Experiment 3: Learning a skill from one demonstration video

<table>
<tr>
<td align="center">
<video src="piper-x/videos/03a-human-box-demonstration.mp4" poster="piper-x/images/human-demo.png" width="352" height="198" controls muted playsinline preload="none" aria-label="Human demonstrates how to lift and return a box">
<a href="piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/human-demo.png"><img src="piper-x/images/03a-human-box-demonstration-preview.webp" width="352" alt="Play the human demonstration: pick up, display, and return a box"></picture></a>
</video>
</td>
<td align="center">
<video src="piper-x/videos/03b-robot-box-skill-execution.mp4" poster="piper-x/images/robot-replay.png" width="352" height="198" controls muted playsinline preload="none" aria-label="Robot trial of the draft skill">
<a href="piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/robot-replay.png"><img src="piper-x/images/03b-robot-box-skill-execution-preview.webp" width="352" alt="Play the draft-skill trial: the robot lifts a box for display"></picture></a>
</video>
</td>
</tr>
<tr>
<td><strong>Fig. 3a</strong> · Human demonstration<br><sub>2× playback · <a href="piper-x/videos/03a-human-box-demonstration.mp4">▶ Full MP4</a></sub></td>
<td><strong>Fig. 3b</strong> · Robot trial<br><sub>2× playback · <a href="piper-x/videos/03b-robot-box-skill-execution.mp4">▶ Full MP4</a></sub></td>
</tr>
</table>

The demonstrator supplied a video and a goal: pick up the box, hold it up for display, then put it back on the table. After `/teach import`, LeapFlow generated a draft skill, `pick-and-show-box`, with three steps: grasp, lift and display, then return. It also recorded the start and end conditions: the box starts flat on the table and should be released and lying flat at the end.

The draft’s `SKILL.md` is for human review; `task.json` describes machine-readable execution conditions. Neither contains joint values that can be sent straight to the arm. If the box is moved, the execution plan still has to be generated from current observations. What carries over to the next run is a set of steps and conditions to check.

The clip on the right shows one trial on the real arm. The skill status was still `active · draft`, with **0 checks verified and 9 unverified**. One trial shows the draft can be taken to the test bench; it does not establish reliable reuse with a different object or in a different workcell.

<a name="demo-handwriting"></a>

### Experiment 4: From a natural-language instruction to handwriting on paper

**Task family: Long-Horizon Contact-Rich Tasks**

> Original prompt: 在本子上写“LEAP”四个大写字母
>
> Translation: Write the four uppercase letters “LEAP” in the notebook.

This run used GPT-6.3-Astra (recorded as `gpt-6.3-astra`). At the start of the recording, the Piper X gripper already held a blue pen and the notebook was already on the table. Picking up the pen and positioning the notebook were outside the scope of this run.

<table>
<tr><td align="center">
<video src="piper-x/videos/04-write-leap.mp4" poster="piper-x/images/write-leap-result.jpg" width="720" height="405" controls muted playsinline preload="none" aria-label="Piper X writes LEAP">
<a href="piper-x/videos/04-write-leap.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/04-write-leap-preview.webp" width="720" alt="Play the handwriting experiment: Piper X writes LEAP in a notebook"></picture></a>
</video>
</td></tr>
<tr><td><strong>Fig. 4</strong> · Piper X writes LEAP<br><sub>53.37 seconds, 6× throughout, silent · <a href="piper-x/videos/04-write-leap.mp4">▶ Full MP4</a></sub></td></tr>
</table>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/write-leap-result.jpg" width="720" alt="Handwriting close-up: LEAP is legible, with a gap in the bottom stroke of L"></a></td></tr>
<tr><td><strong>Fig. 5</strong> · Close-up of the handwriting<br><sub>Open the full-size image to inspect the strokes and the gap in L.</sub></td></tr>
</table>

<details>
<summary>Fig. 6 · Expand the LeapFlow TUI run summary</summary>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-tui.webp"><img src="piper-x/images/write-leap-tui.webp" width="720" alt="TUI summary: handwriting results, motion batches, retracing, and arm state"></a></td></tr>
<tr><td><sub>Values are as reported by the TUI. Open the image at full size to read the details.</sub></td></tr>
</table>

</details>

**Recording and result photo.** The recording shows the gripper moving the pen, lifting it, and repositioning it. `L`, `E`, `A`, and `P` are legible in the photo. The bottom stroke of `L` is thinner and has a gap. The roughly 320-second source recording plays at one constant speed in the demo; pauses and rework were not cut. The `speedup x6` label refers only to playback speed.

**Run summary.** The TUI reports a dry run above the page before writing. It describes tracing the diagonal strokes of `A` with coordinated XY motion and approximating the curve of `P` with short straight segments. The first pass on `L` left too little ink, so the system adjusted the writing height and retraced it in the opposite direction, then checked the result with the D405 wrist camera. The summary reports that all 6 motion batches completed, with 62 steps and about 141.4 seconds of cumulative arm motion. Those figures describe motion within one run: they are neither six independent trials nor an end-to-end duration.

The record shows that the arm wrote four legible letters with a pen already in its gripper and a notebook already in place. It provides no measurements of pen-tip contact force or path error, and no repeat trials with other pens, paper, or workcells. The final photo shows the resulting marks; by itself, it cannot quantify any improvement from retracing the stroke.

### How do we know the task is done?

<table>
<tr>
<td align="center" valign="top"><a href="piper-x/images/leapboard-wrist-camera.png"><img src="piper-x/images/leapboard-wrist-camera.png" width="352" alt="Wrist camera view of the box and fruit near the gripper"></a></td>
<td align="center" valign="top"><a href="piper-x/images/leapboard-channels.png"><img src="piper-x/images/leapboard-channels.png" width="352" alt="Joint and end-effector channels with sample values, units, declared limits, and signal quality"></a></td>
</tr>
<tr>
<td><strong>Fig. 7a</strong> · LeapBoard wrist camera preview</td>
<td><strong>Fig. 7b</strong> · LeapBoard robot arm channel readings</td>
</tr>
</table>

LeapBoard’s joint channels show sample values, units, declared limits, and signal quality. The wrist preview shows objects near the gripper. These answer different questions: joint readings can confirm the arm reached its pose; confirming that an object was released and stayed at the intended location takes a post-action image or an on-site check. Handwriting has the same distinction: reaching a pose does not show whether the pen made a complete stroke. For that, inspect the page. The screenshots illustrate the available observations; they are not synchronized logs of these experiments.

LeapFlow uses the Hardware Context Protocol (HCP) to describe devices, channels, limits, and connection settings. In a multi-node deployment, the LeapFlow Hardware Protocol (LHP) routes requests to the node that owns the device. This article makes no claims about end-to-end performance across nodes. Camera previews are fetched on demand, with privacy consent where applicable. Plans that move hardware go through separate review and approval, and the device side still checks safety conditions.
