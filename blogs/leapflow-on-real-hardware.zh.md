# LeapFlow 实机实验

**简体中文** · [English](leapflow-on-real-hardware.en.md)

这篇博客按工作单元记录 LeapFlow 在真实硬件上的实验。不同硬件拓扑各自记录实验设置、观察结果和验证范围。

## Piper X 工作单元：从抓放、示范学习到纸面书写

「把苹果夹起来，别夹坏，抬高 10 cm，再原路放回。」对人来说，一句话就够了。对机械臂来说，它留下了几个待确认的问题：苹果在哪？夹爪合上后，苹果真的被夹住了吗？放回以后，有什么证据说明任务完成？

前三项是**抓放（Pick-and-Place）**：夹取并放回苹果、移开口香糖盒，以及根据一段演示视频学会抓起盒子并举高展示。

第四项纸面书写是**长时程富接触任务（Long-Horizon Contact-Rich Tasks）**。走笔时笔尖要贴住纸面，换笔画时要抬笔。末端到位不等于写成了字，结果要看纸面上的笔迹。

### 实验设置

| 组件 | 在工作单元里的职责 |
| --- | --- |
| Piper X 与平行夹爪 | 执行抓放与持笔书写动作，回传关节与末端状态 |
| RealSense D435iF / D405 | 提供桌面全景与腕部近景 |
| Jetson Orin NX | 边缘计算节点 |
| LeapFlow | 组织观察、模型决策、计划审批与硬件技能执行；通过 LeapBoard 实时查看任务信号与设备状态 |

**信号如何进入模型。** 任务指令作为文本进入对话，设备读数和动作结果作为结构化工具反馈进入后续推理。相机按需取帧：定位工具返回位置、尺寸等观测结果，需要目视检查时，才把选取的画面作为图像附件交给支持视觉输入的模型，不传连续视频流。

录像保留倍速标注，用于观察动作与交互顺序，不用于测量延迟、精度或重复成功率。短预览会自动循环播放；开启「减少动态效果」时显示静态封面。点击预览或「完整 MP4」可打开完整录像文件。

<a name="demo-apple"></a>

### 实验一：通用 LLM 在物理世界中的感知与控制

**Piper X 夹起苹果，抬升后放回桌面。** DeepSeek-V4.1-Flash-1214（界面显示 `deepseek-flash`）通过 LeapFlow 编排动作并检查反馈，机械臂控制器负责执行运动。

**输入信号：** 一路文字指令、两路相机观测、一路机械臂状态。

- **文字指令**：指定目标物体、抬升高度和放回要求，直接作为任务提示进入 DeepSeek-Flash 的上下文。
- **桌面与腕部视觉（D435iF、D405）**：前者提供苹果与桌面的全景，后者提供夹爪附近的近景。感知工具按需取帧，将苹果的位置、尺寸等视觉观测整理成结构化结果返回模型。
- **机械臂状态（Piper X）**：按需读取末端位姿和夹爪开度，以工具结果回传，供模型在抓取后判断下一步是抬升还是放回。

**小结：** DeepSeek-Flash 结合文字目标、物体几何和机械臂读数选择下一步动作；控制器负责执行运动。

<table>
<tr><td align="center">
<a href="piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/apple.png"><img src="piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="播放苹果抓放：左侧为机械臂，右侧为 LeapFlow TUI"></picture></a>
</td></tr>
<tr><td><strong>图 1</strong> · 苹果抓放与 TUI 轨迹<br><sub>实景 1×，TUI 4× · <a href="piper-x/videos/01-apple-pick-and-place.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

**10 cm 是任务目标，不是测量结果。** 录像也不能确认夹持力、放回误差或苹果有没有被夹伤。两路画面倍速不同，不能据此拆分观测、推理和执行的耗时。

<a name="demo-gum-box"></a>

### 实验二：引入多模态决策模型处理局部动作选择

**Piper X 将蓝色口香糖盒从橙子旁移开。** `deepseek-flash` 编排任务；Decision 3.0 Nano 从候选动作中作选择。

**输入信号：** 文字目标、两路相机画面和执行反馈分配给两个模型。

- **任务目标 → DeepSeek-Flash**：用户指令描述要移动的物体及其与橙子的相对关系。DeepSeek-Flash 根据文字目标拆分任务，把当前子任务交给局部决策模型。
- **视觉与候选动作 → Decision 3.0 Nano**：D435iF 提供桌面布局，D405 提供夹爪附近的画面。选取的帧与当前子任务目标、候选动作一起构成多模态输入，用于选择当前动作。
- **选择与执行反馈 → DeepSeek-Flash**：局部动作的选择结果和控制器执行结果以结构化工具反馈回到任务上下文，供 DeepSeek-Flash 跟踪进度。

**小结：** Decision 3.0 Nano 看画面做局部选择；DeepSeek-Flash 根据目标和反馈编排任务，不需要逐步接收相机画面。

<table>
<tr><td align="center">
<a href="piper-x/videos/02-gum-box-with-decision-model.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/gum-box.png"><img src="piper-x/images/02-gum-box-with-decision-model-preview.webp" width="720" alt="播放口香糖盒实验：Piper X 夹起橙子旁的蓝色盒子"></picture></a>
</td></tr>
<tr><td><strong>图 2</strong> · 把口香糖盒从橙子旁移开<br><sub>实景 1× · <a href="piper-x/videos/02-gum-box-with-decision-model.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

两项抓放的物体和目标不同，没有同任务基线，不能用录像时长比较速度。

<a name="demo-teach"></a>

### 实验三：从一段演示视频学到一个技能

**Piper X 用学到的技能抓起盒子并举高展示。** LeapFlow 从这次演示中提炼出 `pick-and-show-box` 技能草稿。

**输入信号：** 学习阶段只使用文字任务说明和一段演示视频。

- **文字任务说明**：把「抓取、举高展示、放回」作为目标交给 DeepSeek-Flash，说明视频中哪些动作属于要学习的任务。
- **演示视频**：LeapFlow 沿时间轴采样参考帧，保留帧在原视频中的时间信息，再与文字目标一起送入 DeepSeek-Flash。模型据此识别各动作阶段以及任务的起止条件。

**小结：** 模型从文字意图和有时序的图像中提炼任务步骤，不读取实时相机流或机械臂状态，也不复刻演示中的关节轨迹。

<table align="center">
<tr>
<td align="center" valign="top">
<a href="piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/human-demo.png"><img src="piper-x/images/03a-human-box-demonstration-preview.webp" width="384" alt="播放演示视频：抓取、举高和放回盒子"></picture></a>
</td>
<td align="center" valign="top">
<a href="piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/robot-replay.png"><img src="piper-x/images/03b-robot-box-skill-execution-preview.webp" width="384" alt="播放实机结果：机械臂抓起盒子并举高展示"></picture></a>
</td>
</tr>
<tr>
<td align="center"><strong>视频 1</strong> · 演示视频<br><sub>2× 播放 · <a href="piper-x/videos/03a-human-box-demonstration.mp4">▶ 完整 MP4</a></sub></td>
<td align="center"><strong>视频 2</strong> · Piper X 抓起盒子并举高展示<br><sub>学习模型：DeepSeek-V4.1-Flash-1214</sub><br><sub>2× 播放 · <a href="piper-x/videos/03b-robot-box-skill-execution.mp4">▶ 完整 MP4</a></sub></td>
</tr>
</table>

现有记录未验证这项技能能否在其他物体或工位上复用。

<a name="demo-handwriting"></a>

### 实验四：从自然语言指令到纸面书写

**任务类型：长时程富接触任务（Long-Horizon Contact-Rich Tasks）**

**Piper X 在本子上写出了可辨认的 LEAP。** GPT-6.3-Astra 负责规划；实验从笔已夹好、本子已摆好的状态开始。

> 原始提示词：在本子上写“LEAP”四个大写字母

**输入信号：** GPT-6.3-Astra 使用文字指令、机械臂反馈和纸面图像。

- **文字指令**：指定书写内容和位置，直接进入对话上下文；模型据此规划字母布局、走笔和抬笔。
- **机械臂反馈（Piper X）**：末端位姿、夹爪开度和运动批次的执行结果以结构化工具反馈返回。使能状态、故障码和运动状态用于核对设备是否就绪、动作是否正常执行。
- **纸面视觉（D405）**：腕部相机按需拍摄纸面，选取的快照作为图像输入，用于检查可见笔迹，不需要传输连续视频流。

**小结：** 机械臂读数反映动作是否执行，纸面图像反映动作是否留下笔迹；末端到位不等于写成了字。

<table>
<tr><td align="center">
<a href="piper-x/videos/04-write-leap.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/04-write-leap-preview.webp" width="720" alt="播放书写实验：Piper X 持笔在本子上写 LEAP"></picture></a>
</td></tr>
<tr><td><strong>图 4</strong> · Piper X 书写 LEAP<br><sub>53.37 秒，全段 6×，无声 · <a href="piper-x/videos/04-write-leap.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/write-leap-result.jpg" width="720" alt="书写结果特写：纸上可辨认出 LEAP"></a></td></tr>
<tr><td><strong>图 5</strong> · 书写结果特写<br><sub>点击查看原尺寸，观察各笔画。</sub></td></tr>
</table>

<details>
<summary>图 6 · 展开 LeapFlow TUI 运行摘要</summary>

<table>
<tr><td align="center"><a href="piper-x/images/write-leap-tui.webp"><img src="piper-x/images/write-leap-tui.webp" width="720" alt="TUI 摘要：书写结果、运动批次和机械臂状态"></a></td></tr>
<tr><td><sub>运行摘要为 TUI 报告，点击查看原尺寸。</sub></td></tr>
</table>

TUI 记录了 6 个运动批次、62 步，累计机械臂运动约 141.4 秒。这是单次运行的运动时间，不是端到端耗时。记录还包含 D405 相机对纸面的检查。

</details>

现有记录没有测量笔尖接触力或轨迹误差，也没有更换纸笔或工位后的复测。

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

关节读数可以确认机械臂是否到位。盒子有没有被放下、纸上有没有留下笔迹，要靠动作后的图像或现场检查。图 7a 与图 7b 展示的是 LeapBoard 的两种观测方式，不是各次实验的同步日志。

LeapFlow 用硬件上下文协议（HCP）描述设备、通道、限值与连接方式。跨节点部署时，LeapFlow 硬件组网协议（LHP）将请求送到设备所属节点；本文不据此推断跨节点端到端性能。模型按需接收相机帧，任务监控在任务发布图像时更新共享画面；独立预览仅使用缓存、不会启动采集，适用时先征得隐私同意；会产生动作的计划单独审阅和审批，设备侧仍需检查安全条件。

### LeapBoard 实时任务监控

任务运行期间，LeapBoard 会将选定的实时视觉与硬件状态信号送入 runtime 监控视图。在图 8 中，左侧视觉面板随任务共享的相机画面更新，右侧机器人状态面板在滚动的 5 分钟窗口内绘制夹爪位置、控制模式、运动状态、错误码等实时通道；状态栏显示当前会话、轮次、阶段、已用时，以及观察器、看板和渲染耗时。独立预览仅使用缓存画面，不会启动采集。

这条监控信号流与模型输入相互独立：模型仍在需要时接收选定帧和结构化工具观测。

<table>
<tr><td align="center"><a href="piper-x/images/leapboard-runtime-monitor.png"><img src="piper-x/images/leapboard-runtime-monitor.png" width="960" alt="LeapBoard 任务运行监测：左侧实时视觉观察，右侧机器人状态通道"></a></td></tr>
<tr><td><strong>图 8</strong> · LeapBoard 实时任务监控<br><sub>实时视觉与机器人状态信号会实时送入 LeapBoard runtime。点击原图查看通道细节。</sub></td></tr>
</table>

