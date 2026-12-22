# LeapFlow on Real Hardware

[简体中文](leapflow-on-real-hardware.zh.md) · **English**

This blog records LeapFlow experiments on real hardware, one workcell at a time. Each hardware topology has its own setup, observations, and limits on what the results establish.

## Piper X workcell: From a natural-language instruction to a learned skill

“Pick up the apple without damaging it, lift it 10 cm, then put it back where it was.” For a person, that’s one instruction. For a robot arm, it leaves several questions open: Where is the apple? Is it actually held once the gripper closes? After putting it down, what evidence shows the task is done?

Three hands-on experiments with LeapFlow and Piper X explored whether a general-purpose model could sequence actions, whether a specialist could handle local decisions, and what could be learned from one demonstration. The tasks differ, so these are exploratory experiments, not a performance comparison.

### Experimental setup

| Component | Role in the workcell |
| --- | --- |
| Piper X with a parallel gripper | Performs pick-and-place and reports joint and end-effector state |
| RealSense D435iF / D405 | Provide a wide view of the tabletop and a close-up from the wrist |
| Jetson Orin NX | Edge compute node |
| LeapFlow | Coordinates observations, model decisions, plan approval, and hardware skill execution; exposes device state in LeapBoard |

The edited clips retain their playback-speed labels. They show the sequence of actions and interactions. Measuring latency, accuracy, or success rates across repeated trials requires original run records and separate measurements.

### Experiment 1: Perception and control in the physical world with a general-purpose LLM

[![Piper X picking up an apple alongside a cropped view of the LeapFlow TUI](piper-x/images/apple.png)](piper-x/videos/01-apple-pick-and-place.mp4)

[Watch: Apple pick-and-place and the TUI trace](piper-x/videos/01-apple-pick-and-place.mp4) (robot footage at 1×, TUI at 4×)

In this run, `deepseek-flash` broke down the goal, initiated actions through LeapFlow hardware skills, and checked feedback. Servo control stayed on the device side. The footage shows the gripper approaching, grasping, lifting, and returning the apple. The TUI on the right shows tool calls and feedback checks between actions.

There are visible pauses between subtasks. Planning a step at a time lets the model check the previous result before acting again, but adds a decision round between actions. The two views play at different speeds, so the clip cannot attribute individual pauses to observation, inference, or execution. **The 10 cm lift was a target, not a measurement.** Grip force, placement error, and damage also require independent checks.

### Experiment 2: Using a multimodal decision model for local action selection

[![Piper X grasping a blue gum box next to an orange](piper-x/images/gum-box.png)](piper-x/videos/02-gum-box-with-decision-model.mp4)

[Watch: Moving the gum box away from the orange](piper-x/videos/02-gum-box-with-decision-model.mp4) (robot footage at 1×)

“Away from the orange” sets the goal; what the cameras see determines how to act. `deepseek-flash` interprets the goal and coordinates the task. Decision 3.0 Nano, served by vLLM, uses the scene and wrist views to choose among candidate action sequences. The device side executes the approved plan and checks the result with a fresh observation. Watch which object the gripper picks and where the box ends up after release.

This run shows that task planning and local decision-making can be separated. It does not show how much time that saves. The two pick-and-place runs used different objects and goals, with no same-task baseline or timing by stage. Clip length is not a measure of speedup.

### Experiment 3: Learning a skill from one demonstration video

| [Human demonstration](piper-x/videos/03a-human-box-demonstration.mp4) | [Robot execution](piper-x/videos/03b-robot-box-skill-execution.mp4) |
| :---: | :---: |
| <img src="piper-x/images/human-demo.png" alt="Human demonstration preview: the robot arm and a box on the table" width="250"> | <img src="piper-x/images/robot-replay.png" alt="Robot execution preview: the gripper is above the box" width="250"> |

Both clips play at 2× speed.

The demonstrator supplied a video and a goal: pick up the box, hold it up for display, then put it back on the table. After `/teach import`, LeapFlow generated a draft skill, `pick-and-show-box`, with three steps: grasp, lift and display, then return. It also recorded the start and end conditions: the box starts flat on the table and should be released and lying flat at the end.

The draft’s `SKILL.md` is for human review; `task.json` describes machine-readable execution conditions. Neither contains joint values that can be sent straight to the arm. If the box is moved, the execution plan still has to be generated from current observations. What carries over to the next run is a set of steps and conditions to check.

The clip on the right shows one trial on the real arm. The skill status was still `active · draft`, with **0 checks verified and 9 unverified**. One trial shows the draft can be taken to the test bench; it does not establish reliable reuse with a different object or in a different workcell.

### How do we know the task is done?

| [LeapBoard wrist camera preview](piper-x/images/leapboard-wrist-camera.png) | [LeapBoard robot arm channel readings](piper-x/images/leapboard-channels.png) |
| --- | --- |
| ![Wrist camera view of the box and fruit near the gripper](piper-x/images/leapboard-wrist-camera.png) | ![Joint and end-effector channels with sample values, units, declared limits, and signal quality](piper-x/images/leapboard-channels.png) |

LeapBoard’s joint channels show sample values, units, declared limits, and signal quality. The wrist preview shows objects near the gripper. These answer different questions: joint readings can confirm the arm reached its pose; confirming that an object was released and stayed at the intended location takes a post-action image or an on-site check. The screenshots illustrate the available observations; they are not synchronized logs of the three experiments.

LeapFlow uses the Hardware Context Protocol (HCP) to describe devices, channels, limits, and connection settings. In a multi-node deployment, the LeapFlow Hardware Protocol (LHP) routes requests to the node that owns the device. This article makes no claims about end-to-end performance across nodes. Camera previews are fetched on demand, with privacy consent where applicable. Plans that move hardware go through separate review and approval, and the device side still checks safety conditions.
