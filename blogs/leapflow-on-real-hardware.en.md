# LeapFlow on Real Hardware

[简体中文](leapflow-on-real-hardware.zh.md) · **English**

This blog records LeapFlow experiments on real hardware, one workcell at a time. Each hardware topology has its own setup, observations, and limits on what the results establish.

## Piper X workcell: Pick-and-place, learning by demonstration, and handwriting

“Pick up the apple without damaging it, lift it 10 cm, then put it back where it was.” For a person, that’s one instruction. For a robot arm, it leaves several questions open: Where is the apple? Is it actually held once the gripper closes? After putting it down, what evidence shows the task is done?

The first three experiments are **pick-and-place**: picking up and returning an apple, moving a gum box, and learning to pick up and display a box from one demonstration video.

Handwriting is a **Long-Horizon Contact-Rich Task**. The pen tip needs to stay on the page during a stroke and lift between strokes. Reaching the intended pose is not enough; the result is what the pen leaves on the page.

### Experimental setup

| Component | Role in the workcell |
| --- | --- |
| Piper X with a parallel gripper | Executes pick-and-place and pen motions; reports joint and end-effector state |
| RealSense D435iF / D405 | Provide a wide view of the tabletop and a close-up from the wrist |
| Jetson Orin NX | Edge compute node |
| LeapFlow | Coordinates observations, model decisions, plan approval, and hardware skill execution; exposes live task signals and device state in LeapBoard |

**How signals enter the model.** Task instructions enter as text. Device readings and action outcomes return as structured tool results for subsequent reasoning. Camera frames are captured on demand: localization tools return observations such as position and size, while selected frames can be attached as images for visual inspection. The models do not receive a continuous video feed.

Playback-speed labels are retained. The footage shows the sequence of actions and interactions; it does not measure latency, accuracy, or repeatability. The short previews loop automatically unless your system is set to reduce motion. Select a preview or “Full MP4” to open the full recording file.

<a name="demo-apple"></a>

### Experiment 1: Perception and control in the physical world with a general-purpose LLM

**Piper X picked up the apple, lifted it, and returned it to the table.** DeepSeek-V4.1-Flash-1214 (shown as `deepseek-flash` in the interface) sequenced the actions and checked feedback through LeapFlow. The robot controller executed the motion.

**Inputs:** a text instruction, two camera views, and on-demand robot state readings.

- **Text instruction:** The task prompt tells DeepSeek-Flash which object to grasp, how high to lift it, and where to return it.
- **Tabletop and wrist views (D435iF and D405):** One camera gives a wide view of the apple and tabletop; the other shows the area around the gripper. Perception tools take frames on demand and return structured observations such as the apple’s position and size.
- **Robot state (Piper X):** The end-effector pose and gripper opening return as on-demand tool readings. DeepSeek-Flash uses them to decide whether to proceed with lifting or returning the apple.

**In brief:** DeepSeek-Flash combines the text goal, object geometry, and robot state to choose the next action. The controller executes the motion.

<table>
<tr><td align="center">
<a href="piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/apple.png"><img src="piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="Play apple pick-and-place: robot on the left, LeapFlow TUI on the right"></picture></a>
</td></tr>
<tr><td><strong>Fig. 1</strong> · Apple pick-and-place and TUI trace<br><sub>Robot footage at 1×, TUI at 4× · <a href="piper-x/videos/01-apple-pick-and-place.mp4">▶ Full MP4</a></sub></td></tr>
</table>

**The 10 cm lift was a target, not a measurement.** The footage does not establish grip force, placement error, or whether the apple was damaged. The two views play at different speeds, so they cannot be used to time observation, inference, and execution separately.

<a name="demo-gum-box"></a>

### Experiment 2: Using a multimodal decision model for local action selection

**Piper X moved the blue gum box away from the orange.** `deepseek-flash` coordinated the task; Decision 3.0 Nano chose among candidate actions.

**Inputs:** the text goal, two camera views, and execution feedback are split between two models.

- **Task goal → DeepSeek-Flash:** The instruction specifies which object to move and its relation to the orange. DeepSeek-Flash breaks the goal into subtasks and passes the current subtask to the local decision model.
- **Visual observations and candidate actions → Decision 3.0 Nano:** The D435iF shows the tabletop layout; the D405 shows the area near the gripper. Selected frames go to Nano together with the subtask goal and candidate actions, so it can choose the next action.
- **Choice and execution feedback → DeepSeek-Flash:** The selected action and the controller’s execution outcome return as structured tool results so DeepSeek-Flash can track progress.

**In brief:** Decision 3.0 Nano uses images to choose local actions. DeepSeek-Flash coordinates the task from the goal and feedback without needing a fresh camera view for every step.

<table>
<tr><td align="center">
<a href="piper-x/videos/02-gum-box-with-decision-model.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/gum-box.png"><img src="piper-x/images/02-gum-box-with-decision-model-preview.webp" width="720" alt="Play gum-box relocation: Piper X grasps the blue box beside an orange"></picture></a>
</td></tr>
<tr><td><strong>Fig. 2</strong> · Moving the gum box away from the orange<br><sub>Robot footage at 1× · <a href="piper-x/videos/02-gum-box-with-decision-model.mp4">▶ Full MP4</a></sub></td></tr>
</table>

The two pick-and-place runs used different objects and goals, with no same-task baseline. Clip length cannot establish a speedup.

<a name="demo-teach"></a>

### Experiment 3: Learning a skill from one demonstration video

**Piper X used the learned skill to pick up the box and hold it up for display.** LeapFlow drafted `pick-and-show-box` from this demonstration.

**Inputs:** The learning phase uses only a written task description and one demonstration video.

- **Written task description:** The goal tells DeepSeek-Flash which actions to learn from the video: pick up the box, hold it up for display, and put it back.
- **Demonstration video:** LeapFlow samples reference frames along the timeline and sends the images, their timing, and the written goal to DeepSeek-Flash. The model uses them to identify the action phases and the task’s start and end conditions.

**In brief:** The model derives task steps from a written goal and a sequence of images. It needs no live camera feed or robot state during learning and does not copy a joint trajectory from the demonstration.

<table align="center">
<tr>
<td align="center" valign="top">
<a href="piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/human-demo.png"><img src="piper-x/images/03a-human-box-demonstration-preview.webp" width="384" alt="Play the demonstration video: pick up, display, and return a box"></picture></a>
</td>
<td align="center" valign="top">
<a href="piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/robot-replay.png"><img src="piper-x/images/03b-robot-box-skill-execution-preview.webp" width="384" alt="See the result on Piper X: the robot lifts the box for display"></picture></a>
</td>
</tr>
<tr>
<td align="center"><strong>Video 1</strong> · Demonstration video<br><sub>2× playback · <a href="piper-x/videos/03a-human-box-demonstration.mp4">▶ Full MP4</a></sub></td>
<td align="center"><strong>Video 2</strong> · Piper X lifts the box for display<br><sub>Model used to learn the skill: DeepSeek-V4.1-Flash-1214</sub><br><sub>2× playback · <a href="piper-x/videos/03b-robot-box-skill-execution.mp4">▶ Full MP4</a></sub></td>
</tr>
</table>

Reuse with other objects or workcells has not been verified.

<a name="demo-handwriting"></a>

### Experiment 4: From a natural-language instruction to handwriting on paper

**Task family: Long-Horizon Contact-Rich Tasks**

**Piper X wrote a legible “LEAP” in the notebook.** GPT-6.3-Astra planned the motion. The pen was already in the gripper and the notebook was already in place.

> Original prompt: 在本子上写“LEAP”四个大写字母
>
> Translation: Write the four uppercase letters “LEAP” in the notebook.

**Inputs:** GPT-6.3-Astra uses a text instruction, robot feedback, and images of the page.

- **Text instruction:** The prompt specifies what to write and where. The model uses it to plan letter layout, strokes, and pen lifts.
- **Robot feedback (Piper X):** End-effector pose, gripper opening, and motion-batch outcomes return as structured tool results. Drive enable status, fault codes, and motion status help verify whether the arm is ready and whether motions ran as expected.
- **Page images (D405):** The wrist camera captures the page on demand. Selected snapshots enter as image inputs for inspecting the ink marks; no continuous video feed is required.

**In brief:** Robot readings show whether the motions ran. Images of the page show whether those motions left visible strokes. Reaching the intended pose is not enough to establish that a letter was written.

<table>
<tr><td align="center">
<a href="piper-x/videos/04-write-leap.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/04-write-leap-preview.webp" width="720" alt="Play the handwriting experiment: Piper X writes LEAP in a notebook"></picture></a>
</td></tr>
<tr><td><strong>Fig. 4</strong> · Piper X writes LEAP<br><sub>53.37 seconds, 6× throughout, silent · <a href="piper-x/videos/04-write-leap.mp4">▶ Full MP4</a></sub></td></tr>
</table>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/write-leap-result.jpg" width="720" alt="Handwriting close-up: LEAP is legible"></a></td></tr>
<tr><td><strong>Fig. 5</strong> · Close-up of the handwriting<br><sub>Open the full-size image to inspect the strokes.</sub></td></tr>
</table>

<details>
<summary>Fig. 6 · Expand the LeapFlow TUI run summary</summary>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-tui.webp"><img src="piper-x/images/write-leap-tui.webp" width="720" alt="TUI summary: handwriting results, motion batches, and arm state"></a></td></tr>
<tr><td><sub>Values are as reported by the TUI. Open the image at full size to read the details.</sub></td></tr>
</table>

The TUI reports 6 motion batches, 62 steps, and about 141.4 seconds of cumulative arm motion. That is motion time within one run, not end-to-end duration. The summary also records a check of the page with the D405 camera.

</details>

The record does not include measurements of pen-tip contact force or path error, or repeat trials with other pens, paper, or workcells.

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

Joint readings can confirm that the arm reached its pose. To see whether it released the box or left ink on the page, check a post-action image or look at the workcell. Fig. 7a and 7b illustrate these two kinds of evidence; they are not synchronized logs of the experiments.

LeapFlow uses the Hardware Context Protocol (HCP) to describe devices, channels, limits, and connection settings. In a multi-node deployment, the LeapFlow Hardware Protocol (LHP) routes requests to the node that owns the device. This article makes no claims about end-to-end performance across nodes. Camera frames reach the model on demand or update the task monitor when the task publishes them; independent previews use cached frames and do not start capture, with privacy consent where applicable. Plans that move hardware go through separate review and approval, and the device side still checks safety conditions.

### Real-time task monitoring in LeapBoard

While a task is running, LeapBoard feeds selected live vision and hardware-state signals into the runtime monitor. In Fig. 8, the vision pane updates from the task-shared camera frame, while the robot-state pane plots live channels such as gripper position, control mode, motion status, and error codes over a rolling five-minute window. The status bar reports the active session, turn, stage, elapsed time, and observer/board/render timings. Independent previews use cached frames and do not start capture.

This monitoring stream is separate from what the model receives: the model still gets selected frames and structured tool observations on demand during its turn.

<table>
<tr><td align="center"><a href="piper-x/images/leapboard-runtime-monitor.png"><img src="piper-x/images/leapboard-runtime-monitor.png" width="960" alt="LeapBoard task runtime monitor: live camera observation on the left and robot state channels on the right"></a></td></tr>
<tr><td><strong>Fig. 8</strong> · LeapBoard real-time task monitoring<br><sub>Live vision and robot-state signals are fed into the LeapBoard runtime. Open the full-size image to read the channel details.</sub></td></tr>
</table>
