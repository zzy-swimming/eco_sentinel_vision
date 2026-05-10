\# Eco-Sentinel Vision (生态哨兵视觉感知系统 - ROS2 版)



本项目是“生态哨兵”空地协同入侵植物治理系统的核心视觉中间件。旨在实现从“高空无人机广域巡检”到“地面机器人精准防误拔”的全链路视觉覆盖。



代码架构已面向 ROS2 联调进行深度解耦，底层算法核心与 ROS2 通信节点相互独立，提供开箱即用的跨节点数据握手能力。



\## 📊 项目模块进度矩阵 (Status Matrix)



| 模块代号 | 核心网络架构 | 部署载体 | 对接协作组 | 当前工程状态 |

| :--- | :--- | :--- | :--- | :--- |

| \*\*目的一：广域初筛\*\* | YOLOv8-P2 (四头魔改) | 无人机 | 无人机飞控组 | 🚧 \*\*\[WIP] 算法魔改与本地训练中\*\* |

| \*\*目的二：防误拔终端\*\* | RegNetX-400MF | 地面机器人 | 控制组 | ✅ \*\*\[READY] ROS2 节点已封板可联调\*\* |

| \*\*目的三：多模态融合\*\* | SIFT + PaRNet 双流 | 地面机器人 | 硬件组、决策组 | ✅ \*\*\[READY] ROS2 节点已封板可联调\*\* |



\---



\## 核心功能特性 (已封板交付模块)



\* \*\*\[目的三] 双模态融合感知引擎 (PaRNet)：\*\* 基于 SIFT 前端物理对齐与 PaRNet 双流网络，同步处理 RGB 彩色与 IR 红外图像，输出高维融合特征，为决策层生成“预警地图”提供底层数据支撑。内置 IR 单通道防御性降维机制，免疫伪彩色图爆雷。

\* \*\*\[目的二] 终极防误拔终端 (RegNetX)：\*\* 部署于机械臂执行末端，基于极高置信度双阈值机制（>98%）。仅当目标被明确判定为入侵植物时下发 `EXECUTE\_CLEAR` 指令，面对未知遮挡或负样本（含全黑视野）强制下发 `ABORT\_AND\_REPORT`，提供 100% 的硬件安全兜底。



\*(注：目的一的功能特性说明将在 P2 微尺度检测头与 Focal-EIoU 损失层验证通过后同步更新至本仓库。)\*



\## 工程目录概览



本功能包遵循标准的 ROS2 Python Package 规范：



\* `eco\_sentinel\_vision/`：ROS2 节点源码区。

&#x20; \* `core/`：纯算法黑盒 API（不含任何 ROS 依赖）。

&#x20; \* `classifier\_node.py`：防误拔节点（对接控制组）。

&#x20; \* `fusion\_node.py`：多模态融合节点（对接硬件组、决策组）。

&#x20; \* `uav\_detect\_node.py`：\*\*\[待建]\*\* 无人机初筛联调节点。

\* `weights/`：模型权重存放区（因 GitHub 容量限制，需手动下载放置）。

\* `test\_api\_local.py` \& `test\_fusion\_local.py`：本地管线离线连通性测试脚本。



\## 联调环境与依赖准备



强烈建议在配备 NVIDIA GPU（推荐 RTX 40 系列，需支持 CUDA 11.8+）的 Linux 机器上进行部署。



\*\*系统依赖列表：\*\*

\* ROS2 (推荐 Humble 或 Foxy 版本)

\* `cv\_bridge` 与 `message\_filters` (ROS2 视觉处理标配库)



\*\*Python 算法依赖列表：\*\*

在工作空间下执行以下命令安装核心引擎：

`pip install torch>=2.0.0 torchvision>=0.15.0 opencv-python>=4.5.0 numpy>=1.21.0 ultralytics`



\## 极其关键：模型权重挂载



为防止 Git 仓库卡死，本项目的深度学习 `.pth` 权重文件未被包含在代码库中。在执行 `colcon build` 之前，\*\*必须\*\*完成以下挂载操作，否则节点启动将抛出空指针异常。



\*\*挂载步骤：\*\*

1\. 联系视觉组（算法负责人）获取网盘下载链接。

2\. 下载防误拔分类权重，重命名为 `robot\_final\_model.pth`。

3\. 下载多模态融合权重，重命名为 `parnet\_overfit.pth`。

4\. 将上述文件精准放置于本工程的 `weights/` 目录下。



\## 编译与节点启动指令



将本文件夹置于你的 ROS2 工作空间（如 `\~/ros2\_ws/src/`）下，依次执行：



\*\*执行编译：\*\*

`cd \~/ros2\_ws`

`colcon build --packages-select eco\_sentinel\_vision`

`source install/setup.bash`



\*\*点火启动已交付节点：\*\*

`ros2 run eco\_sentinel\_vision classifier\_node`

`ros2 run eco\_sentinel\_vision fusion\_node`



\## 跨组联调接口契约 (API Contract)



本环节定义了视觉组与其他各组模块之间的数据握手标准，请硬件组、决策组、控制组严格对齐以下 Topic 名称与数据类型。



\*\*分类防误拔节点 (`classifier\_node`) 契约：\*\*

\* 订阅的话题 (输入)：`/hardware/camera/close\_up\_image` \[数据类型: `sensor\_msgs/Image`]（来源：硬件组，机械臂末端相机近景图）。

\* 发布的话题 (输出)：`/vision/execution\_command` \[数据类型: `std\_msgs/String`]（去向：控制组，格式为 `指令:置信度`，如 `EXECUTE\_CLEAR:0.99`）。



\*\*多模态融合节点 (`fusion\_node`) 契约：\*\*

\* 订阅的话题 (输入)：需同时订阅 `/hardware/camera/rgb` 与 `/hardware/camera/ir` \[数据类型: `sensor\_msgs/Image`]（本节点内置 `ApproximateTimeSynchronizer` 容差为 0.05秒）。

\* 发布的话题 (输出)：`/vision/fusion\_warning\_map\_data` \[数据类型: `std\_msgs/String`]（去向：决策组，提供 JSON 序列化后的融合特征数据）。

