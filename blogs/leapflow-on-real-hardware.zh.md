# LeapFlow 实机实验

**简体中文** · [English](leapflow-on-real-hardware.en.md)

这篇博客按工作单元记录 LeapFlow 在真实硬件上的实验。不同硬件拓扑各自记录实验设置、观察结果和验证范围。

## Piper X 工作单元：从抓放、示范学习到纸面书写

「把苹果夹起来，别夹坏，抬高 10 cm，再原路放回。」对人来说，一句话就够了。对机械臂来说，它留下了几个待确认的问题：苹果在哪？夹爪合上后，苹果真的被夹住了吗？放回以后，有什么证据说明任务完成？

前三项实验涉及的机械臂动作都属于**抓放（Pick-and-Place）**。苹果抓放看通用模型如何编排动作；移动口香糖盒看专门的模型能否承担局部动作选择；第三项关注如何从视频生成技能草稿，真机试跑的动作仍是抓起盒子、举高展示、再放回。

第四项纸面书写属于**长时程富接触任务（Long-Horizon Contact-Rich Tasks）**。难点不在于耗时更长。在这里，抓放主要检查物体有没有夹住、释放后到了哪里；书写还要求笔尖在每一笔中沿轨迹与纸面接触，换笔画时抬笔，落墨不足时补写。末端到位也不代表笔画完整，结果得看纸面。这是任务要求上的区别；四项实验的任务和设置不同，不能用来量化难度或比较模型性能。

### 实验设置

| 组件 | 在工作单元里的职责 |
| --- | --- |
| Piper X 与平行夹爪 | 执行抓放与持笔书写动作，回传关节与末端状态 |
| RealSense D435iF / D405 | 提供桌面全景与腕部近景 |
| Jetson Orin NX | 边缘计算节点 |
| LeapFlow | 组织观察、模型决策、计划审批与硬件技能执行；通过 LeapBoard 查看设备状态 |

录像保留倍速标注，用于观察动作与交互顺序，不用于测量延迟、精度或重复成功率。GitHub 上，点击动态预览或「完整 MP4」可打开录像文件；预览只截取片段。

<a name="demo-apple"></a>

### 实验一：通用 LLM 在物理世界中的感知与控制

<table>
<tr><td align="center">
<video src="piper-x/videos/01-apple-pick-and-place.mp4" poster="piper-x/images/apple.png" width="720" height="405" controls muted playsinline preload="none" aria-label="苹果抓放与 TUI 轨迹">
<a href="piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/apple.png"><img src="piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="播放苹果抓放：左侧为机械臂，右侧为 LeapFlow TUI"></picture></a>
</video>
</td></tr>
<tr><td><strong>图 1</strong> · 苹果抓放与 TUI 轨迹<br><sub>实景 1×，TUI 4× · <a href="piper-x/videos/01-apple-pick-and-place.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

这次由 DeepSeek-V4.1-Flash-1214（运行界面显示 `deepseek-flash`）拆解目标，通过 LeapFlow 的硬件技能发起动作、检查反馈；伺服控制由设备侧承担。现场画面可以看到夹爪接近、夹持、抬升和放回。右侧 TUI 记录了动作之间的工具调用与反馈检查。

子任务之间能看到停顿。逐步编排让模型可以在下一次动作前检查上一步结果，也让每一步多了一轮决策等待。由于两侧画面使用不同倍速，无法把停顿逐段归因给观测、推理或执行。**10 cm 是任务目标，不是测量结果**；夹持力、放回误差和有无损伤也需要独立检查。

<a name="demo-gum-box"></a>

### 实验二：引入多模态决策模型处理局部动作选择

<table>
<tr><td align="center">
<video src="piper-x/videos/02-gum-box-with-decision-model.mp4" poster="piper-x/images/gum-box.png" width="720" height="405" controls muted playsinline preload="none" aria-label="把口香糖盒从橙子旁移开">
<a href="piper-x/videos/02-gum-box-with-decision-model.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/gum-box.png"><img src="piper-x/images/02-gum-box-with-decision-model-preview.webp" width="720" alt="播放口香糖盒实验：Piper X 夹起橙子旁的蓝色盒子"></picture></a>
</video>
</td></tr>
<tr><td><strong>图 2</strong> · 把口香糖盒从橙子旁移开<br><sub>实景 1× · <a href="piper-x/videos/02-gum-box-with-decision-model.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

「远离橙子」定义了目标，现场画面决定了怎么做。`deepseek-flash` 负责理解目标和编排任务；由 vLLM 托管的 Decision 3.0 Nano 读取场景与腕部画面，从候选动作序列中作选择。设备侧执行获准的计划，再用新观测检查结果。观察录像时，重点看夹爪选中的物体，以及盒子释放后的位置。

这次实机运行展示了任务编排与局部决策可以分开。它没有回答这套分工能快多少：两次抓放用的是不同物体、不同任务，现有记录没有同任务基线，也没有分阶段计时。录像长短不能用来估算加速比。

<a name="demo-teach"></a>

### 实验三：从一段示范视频学到一个技能

<table>
<tr>
<td align="center">
<video src="piper-x/videos/03a-human-box-demonstration.mp4" poster="piper-x/images/human-demo.png" width="352" height="198" controls muted playsinline preload="none" aria-label="人工示范抓取、举高和放回盒子">
<a href="piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/human-demo.png"><img src="piper-x/images/03a-human-box-demonstration-preview.webp" width="352" alt="播放人工示范：抓取、举高和放回盒子"></picture></a>
</video>
</td>
<td align="center">
<video src="piper-x/videos/03b-robot-box-skill-execution.mp4" poster="piper-x/images/robot-replay.png" width="352" height="198" controls muted playsinline preload="none" aria-label="机械臂试跑技能草稿">
<a href="piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/robot-replay.png"><img src="piper-x/images/03b-robot-box-skill-execution-preview.webp" width="352" alt="播放技能草稿试跑：机械臂抓起盒子进行展示"></picture></a>
</video>
</td>
</tr>
<tr>
<td><strong>图 3a</strong> · 人工示范<br><sub>2× 播放 · <a href="piper-x/videos/03a-human-box-demonstration.mp4">▶ 完整 MP4</a></sub></td>
<td><strong>图 3b</strong> · 机械臂试跑<br><sub>2× 播放 · <a href="piper-x/videos/03b-robot-box-skill-execution.mp4">▶ 完整 MP4</a></sub></td>
</tr>
</table>

示范者给出视频和一句目标：抓起盒子，在空中展示，再放回桌面。用 `/teach import` 导入后，LeapFlow 生成 `pick-and-show-box` 草稿，把动作组织成「抓取 → 举高展示 → 放回」，并写下起止条件：盒子起初平放在桌面上，动作结束后应已释放并平放。

草稿里的 `SKILL.md` 供人审阅，`task.json` 描述机器可读取的执行条件。两者都不包含可直接下发的关节值；换了摆放位置，仍需根据当前观测生成执行计划。这次留下的是可供下一次运行检查的步骤和条件。

右侧记录了一次真机试跑。技能状态仍为 `active · draft`，验证计数为 **0 项已验证、9 项未验证**。能运行一次，说明草稿已经可以进入试跑流程；能否在换物体、换工位后稳定复用，留待后续验证。

<a name="demo-handwriting"></a>

### 实验四：从自然语言指令到纸面书写

**任务类型：长时程富接触任务（Long-Horizon Contact-Rich Tasks）**

> 原始提示词：在本子上写“LEAP”四个大写字母

本次使用 GPT-6.3-Astra（记录标识 `gpt-6.3-astra`）。录像开始时，Piper X 的夹爪已经夹住蓝色笔，本子已摆在工作台上。任务从这一起始状态开始，不包含取笔或摆放本子。

<table>
<tr><td align="center">
<video src="piper-x/videos/04-write-leap.mp4" poster="piper-x/images/write-leap-result.jpg" width="720" height="405" controls muted playsinline preload="none" aria-label="Piper X 书写 LEAP">
<a href="piper-x/videos/04-write-leap.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/04-write-leap-preview.webp" width="720" alt="播放书写实验：Piper X 持笔在本子上写 LEAP"></picture></a>
</video>
</td></tr>
<tr><td><strong>图 4</strong> · Piper X 书写 LEAP<br><sub>53.37 秒，全段 6×，无声 · <a href="piper-x/videos/04-write-leap.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/write-leap-result.jpg" width="720" alt="书写结果特写：纸上可辨认出 LEAP，L 的底部横画有断墨"></a></td></tr>
<tr><td><strong>图 5</strong> · 书写结果特写<br><sub>点击查看原尺寸，观察各笔画与断墨处。</sub></td></tr>
</table>

<details>
<summary>图 6 · 展开 LeapFlow TUI 运行摘要</summary>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-tui.webp"><img src="piper-x/images/write-leap-tui.webp" width="720" alt="TUI 摘要：书写结果、运动批次、补写记录和机械臂状态"></a></td></tr>
<tr><td><sub>运行摘要为 TUI 报告，点击查看原尺寸。</sub></td></tr>
</table>

</details>

**录像与结果照片。** 录像可见夹爪持笔移动、抬笔和换位；结果照片上能辨认出 `L`、`E`、`A`、`P`，`L` 的底部横画仍偏细，有一处断墨。展示版对约 320 秒的原始录像统一加速，不删去其中的等待或返工片段。水印 `speedup x6` 只表示播放倍速。

**运行摘要。** TUI 报告先做了悬空演练，再下笔书写：`A` 的斜笔画由 XY 双轴联动完成，`P` 的弧线用短直线段逼近。第一遍 `L` 落墨不足，调整书写高度后反向补写，并用 D405 腕部相机检查结果。摘要列出本次 6 个运动批次均完成，共 62 步，累计机械臂运动约 141.4 秒。这是同一次运行的批次和运动时间记录，不是 6 次独立试验，也不是端到端耗时。

这次记录能支持的结论是：在已夹好笔、已摆好本子的条件下，机械臂写出了可辨认的四个字母。现有材料未提供笔尖接触力或轨迹误差的测量，也未记录更换纸笔或工位后的重复试验。照片显示的是最终笔迹，不能单独证明补写带来了多少改善。

### 怎么知道任务真的完成了？

<table>
<tr>
<td align="center" valign="top"><a href="piper-x/images/leapboard-wrist-camera.png"><img src="piper-x/images/leapboard-wrist-camera.png" width="352" alt="腕部相机预览显示夹爪附近的盒子和水果"></a></td>
<td align="center" valign="top"><a href="piper-x/images/leapboard-channels.png"><img src="piper-x/images/leapboard-channels.png" width="352" alt="机械臂关节和末端通道显示采样值、单位、声明限值和质量"></a></td>
</tr>
<tr>
<td><strong>图 7a</strong> · LeapBoard 腕部相机预览</td>
<td><strong>图 7b</strong> · LeapBoard 机械臂通道读数</td>
</tr>
</table>

LeapBoard 上的关节通道显示采样值、单位、声明限值和信号质量；腕部预览可以检查夹爪附近的物体。这两类信息回答的是不同问题：关节读数能确认机械臂是否到位，物体是否已经释放、是否留在目标位置，还需要动作后的图像或现场检查。书写也是如此：机械臂到位并不等于笔尖留下了完整笔迹，还要检查纸面。上图用于说明观测方式，不作为本节各次实验的同步日志。

LeapFlow 用硬件上下文协议（HCP）描述设备、通道、限值与连接方式。跨节点部署时，LeapFlow 硬件组网协议（LHP）将请求送到设备所属节点；本文不据此推断跨节点端到端性能。相机预览按需获取，适用时先征得隐私同意；会产生动作的计划单独审阅和审批，设备侧仍需检查安全条件。

