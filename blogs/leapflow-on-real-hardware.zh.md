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
| LeapFlow | 组织观察、模型决策、计划审批与硬件技能执行；通过 LeapBoard 查看设备状态 |

录像保留倍速标注，用于观察动作与交互顺序，不用于测量延迟、精度或重复成功率。短预览会自动循环播放；开启「减少动态效果」时显示静态封面。点击预览或「完整 MP4」可打开完整录像文件。

<a name="demo-apple"></a>

### 实验一：通用 LLM 在物理世界中的感知与控制

**Piper X 夹起苹果，抬升后放回桌面。** DeepSeek-V4.1-Flash-1214（界面显示 `deepseek-flash`）通过 LeapFlow 编排动作并检查反馈，机械臂控制器负责执行运动。

<table>
<tr><td align="center">
<a href="piper-x/videos/01-apple-pick-and-place.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/apple.png"><img src="piper-x/images/01-apple-pick-and-place-preview.webp" width="720" alt="播放苹果抓放：左侧为机械臂，右侧为 LeapFlow TUI"></picture></a>
</td></tr>
<tr><td><strong>图 1</strong> · 苹果抓放与 TUI 轨迹<br><sub>实景 1×，TUI 4× · <a href="piper-x/videos/01-apple-pick-and-place.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

**10 cm 是任务目标，不是测量结果。** 录像也不能确认夹持力、放回误差或苹果有没有被夹伤。两路画面倍速不同，不能据此拆分观测、推理和执行的耗时。

<a name="demo-gum-box"></a>

### 实验二：引入多模态决策模型处理局部动作选择

**Piper X 将蓝色口香糖盒从橙子旁移开。** `deepseek-flash` 编排任务；Decision 3.0 Nano 根据相机画面从候选动作中作选择。

<table>
<tr><td align="center">
<a href="piper-x/videos/02-gum-box-with-decision-model.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/gum-box.png"><img src="piper-x/images/02-gum-box-with-decision-model-preview.webp" width="720" alt="播放口香糖盒实验：Piper X 夹起橙子旁的蓝色盒子"></picture></a>
</td></tr>
<tr><td><strong>图 2</strong> · 把口香糖盒从橙子旁移开<br><sub>实景 1× · <a href="piper-x/videos/02-gum-box-with-decision-model.mp4">▶ 完整 MP4</a></sub></td></tr>
</table>

这次结果说明任务编排与局部动作选择可以交给不同模型。两项抓放的物体和目标不同，没有同任务基线，不能用录像时长比较速度。

<a name="demo-teach"></a>

### 实验三：从一段演示视频学到一个技能

**Piper X 用学到的技能抓起盒子并举高展示。** LeapFlow 从一段演示视频和一句任务说明中提炼出 `pick-and-show-box` 技能草稿。

<table>
<tr>
<td align="center">
<a href="piper-x/videos/03a-human-box-demonstration.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/human-demo.png"><img src="piper-x/images/03a-human-box-demonstration-preview.webp" width="352" alt="播放演示视频：抓取、举高和放回盒子"></picture></a>
</td>
<td align="center">
<a href="piper-x/videos/03b-robot-box-skill-execution.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/robot-replay.png"><img src="piper-x/images/03b-robot-box-skill-execution-preview.webp" width="352" alt="播放实机结果：机械臂抓起盒子并举高展示"></picture></a>
</td>
</tr>
<tr>
<td><strong>图 3a</strong> · 演示视频<br><sub>2× 播放 · <a href="piper-x/videos/03a-human-box-demonstration.mp4">▶ 完整 MP4</a></sub></td>
<td><strong>图 3b</strong> · Piper X 抓起盒子并举高展示<br><sub>学习模型：DeepSeek-V4.1-Flash-1214</sub><br><sub>2× 播放 · <a href="piper-x/videos/03b-robot-box-skill-execution.mp4">▶ 完整 MP4</a></sub></td>
</tr>
</table>

学到的是任务步骤和起止条件，不是固定的关节轨迹。现有记录未验证这项技能能否在其他物体或工位上复用。

<a name="demo-handwriting"></a>

### 实验四：从自然语言指令到纸面书写

**任务类型：长时程富接触任务（Long-Horizon Contact-Rich Tasks）**

**Piper X 在本子上写出了可辨认的 LEAP，`L` 的底部横画有一处断墨。** GPT-6.3-Astra 负责规划；实验从笔已夹好、本子已摆好的状态开始。

> 原始提示词：在本子上写“LEAP”四个大写字母

<table>
<tr><td align="center">
<a href="piper-x/videos/04-write-leap.mp4"><picture><source media="(prefers-reduced-motion: reduce)" srcset="piper-x/images/write-leap-result.jpg"><img src="piper-x/images/04-write-leap-preview.webp" width="720" alt="播放书写实验：Piper X 持笔在本子上写 LEAP"></picture></a>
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

TUI 记录了 6 个运动批次、62 步，累计机械臂运动约 141.4 秒。这是单次运行的运动时间，不是端到端耗时。记录还包含对 `L` 的补写和 D405 相机检查。

</details>

现有记录没有测量笔尖接触力或轨迹误差，也没有更换纸笔或工位后的复测。最终照片不能量化补写带来的改善。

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

关节读数可以确认机械臂是否到位。盒子有没有被放下、纸上有没有留下笔迹，要靠动作后的图像或现场检查。上图展示的是 LeapBoard 的两种观测方式，不是各次实验的同步日志。

LeapFlow 用硬件上下文协议（HCP）描述设备、通道、限值与连接方式。跨节点部署时，LeapFlow 硬件组网协议（LHP）将请求送到设备所属节点；本文不据此推断跨节点端到端性能。相机预览按需获取，适用时先征得隐私同意；会产生动作的计划单独审阅和审批，设备侧仍需检查安全条件。

