# 基于目标检测的手势操控

摄像头前张开手掌，画面上的页码增加；握拳返回上一页；竖起拇指切换当前页的收藏状态。浏览器显示检测框、置信度和操作结果，也可以把画面录成视频。推理在单张 RTX 5090 上执行。

## 摄像头近景测试

两套系统接收相同的 JPEG 图像。长边最多 384 像素，编码质量为 62，模拟浏览器送入检测器的画面。表中列出按人员留出的公开测试结果。单阶段模型直接从全图读出手势，两阶段系统增加自训手部定位器和局部分类器。

| 测试条件 | 指标 | 单阶段 | 两阶段 |
| --- | --- | ---: | ---: |
| 整图 1,189 张 | 框精确率 / 召回率 / F1，IoU ≥ 0.5 | 93.24% / 91.12% / 92.17% | 94.82% / 92.32% / 93.55% |
| 无指令整图 356 张 | 至少输出一个指令框的图数 | 48 | 35 |
| 正常近景，各类 50 张 | 张掌 / 握拳 / 竖拇指类别正确数 | 37 / 25 / 32 | 50 / 50 / 49 |
| 同一近景加局部阴影 | 张掌 / 握拳 / 竖拇指类别正确数 | 36 / 19 / 22 | 49 / 50 / 47 |
| 四种非指令近景，各类 20 张 | 正常 / 阴影下输出指令框的图数 | 17 / 14 | 1 / 0 |

近景取测试标注框附近的画面，两种方法接收同一张裁剪图，分别预测手框和类别。在 150 张正常近景上，同时满足最高分预测类别正确且框 IoU ≥ 0.5 的数量由 84 增至 149，加阴影时由 75 增至 145。负例列统计单帧输出，实际翻页还需跨帧确认。两阶段系统在整图测试中有 389 张使用近景分支。这里的公开静态图和阴影变换不能代替真人摄像验证。[验证与测试明细、模型 SHA-256](results.json)

## 单阶段检测器对照

训练、验证、测试各含 5,502、662、1,189 张图像，人员互不重叠。三组均训练 24 轮。表中最后一列统计没有三种指令手势、但出现了超过阈值预测的测试照片。

| 训练方案 | 验证 mAP50 | 测试 mAP50 | 测试精确率 | 测试召回率 | 负例图误检 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 直接相加，无增强 | 94.54% | 92.07% | 88.00% | 88.96% | 76 / 356 |
| 直接相加，有增强 | 98.60% | 97.25% | 94.60% | 94.60% | 39 / 356 |
| 空间门控，有增强 | 98.50% | 97.09% | 96.80% | 90.76% | 23 / 356 |

验证集选中了有增强的直接相加模型。门控版在其验证集阈值下误检较少，测试召回率也较低。本次每组只运行一个种子。仓库中的 TorchScript 和元数据可直接用于演示。[分项指标与权重校验值](results.json) · [基线到改写版本的 Git 差异](https://github.com/yixuwang06/aiml/compare/b158a75...6836421)

## 复现实验

训练和推理依赖 Python、支持 RTX 5090 的 CUDA 版 PyTorch、NumPy 和 Pillow。课程实验使用 PyTorch 2.11.0。训练与演示脚本均向 Students 分区的 `qos_stu_default` 申请四小时、一张 RTX 5090、四个 CPU 核和 16 GiB 内存。脚本默认使用 `$HOME/miniconda3/envs/dl/bin` 下的解释器。

```sh
git clone --depth 1 https://github.com/yixuwang06/aiml.git
cd aiml/gesture-control
sbatch gesture.sbatch
```

作业下载固定版本的 HaGRID 384p 压缩包和普通 ImageNet-1K ResNet-18 参数，核对两个文件的完整 SHA-256。三组单阶段模型共享人员划分和训练预算，各按验证集 mAP@0.5 选轮次，再按验证集 F1 定阈值。增强的直接相加模型和门控模型以验证集 mAP50 决定部署版本，平局选直接相加，选择写入 `runs/selected.txt`。随后在完整公开子集的训练划分上拟合手部定位器和四类局部分类器，再运行验证、测试和演示服务。完整命令在 `run_ready.sh`。重训可使用新克隆的目录，避免覆盖自己的运行结果。

| 文件 | 用途 |
| --- | --- |
| `fetch_inputs.py`、`data_prep.py` | 断点下载、文件哈希校验、按人划分、生成归一化手框 |
| `model.py`、`train.py` | 网络、目标生成、训练、按类 AP50 评估和 TorchScript 导出 |
| `prepare_full.py`、`locator_data.py` | 保留完整子集的手框，训练单类手部定位器时生成近景和曝光增强 |
| `roi_model.py`、`train_roi.py` | 共享方形裁剪函数，训练四类 ResNet-18 局部分类器 |
| `evaluate_camera.py` | 在同一批 JPEG 上对比整图、近景、阴影和非指令手型 |
| `select_model.py` | 对齐训练设置，以验证集结果选择部署模型 |
| `evidence.py` | 统计非指令手势的单帧误检，绘制预测与标注对照，检查 HTTP 指令链路 |
| `demo_server.py`、`demo.html` | 摄像帧推理、动作防重复触发、实时摄像预览和本人视频录制 |

## 从基线到门控模型

原版在 1/8 分辨率上直接相加浅层特征 F 和上采样后的深层特征 C。新版本把两路各 64 通道的结果拼接，用 1×1 卷积得到逐位置权重 g = 2·sigmoid(conv([F,C]))，再计算 (2−g)·F + g·C。门控卷积零初始化，使训练开始时 g = 1。用同一训练入口的 `--fusion sum` 和 `--fusion gated` 切换结构，检查点记录结构选择，旧检查点默认使用 sum。`test_fusion.py` 在 5090 上检查起始输出相等、梯度可达，以及新增的 129 个参数。

控制端原先逐帧取最高置信度框。当前接口 `HandTracker.choose` 先按框的位置和大小关联同一只手，再把选中手势交给防抖状态机。HTTP 输出中的 `tracking.selected` 指向参与控制的检测框。运行 `python test_tracking.py -v` 可检验双手分数交替、遮挡及接管行为。

## 摄像头输入评测

在单张 RTX 5090 的作业内，使用 `runs/selected.txt` 指定的单阶段模型，并从 `runs/locator/detector.ts`、`runs/roi/classifier.ts` 及各自的 `metadata.json` 加载自训手部定位器和四类局部分类器。两种方案接收相同的 384 像素长边 JPEG。先在验证集检查整图、标注框近景和局部阴影诊断，锁定权重和阈值后，再运行测试集命令。

```sh
selected=$(cat runs/selected.txt)
python evaluate_camera.py --split val --run "runs/$selected" --locator runs/locator --roi runs/roi --out evidence/camera_eval_val.json
python evaluate_camera.py --split test --run "runs/$selected" --locator runs/locator --roi runs/roi --out evidence/camera_eval.json
```

命令需要 `data/manifests` 和原 ZIP 中的负例手框标注。首次仅下载部署权重的读者，可以在分配的 5090 作业中运行下面两条命令准备评测数据。相机整图 AP50 只计算超过两种方案各自部署阈值的输出，常规 AP50 则使用保存的低分候选。

```sh
python fetch_inputs.py --out inputs --only data
python data_prep.py --zip inputs/hagrid-sample-30k-384p.zip --out data
```


## 摄像头近景的改写

先用全图找手，再看局部手形。这一处理顺序参考了 Google Research 的实时手部跟踪方法。我们的定位器沿用原来的中心点网络，在 HaGRID 公开样本的所有手框上学习一个“手”类别。训练中随机放大手的位置，并改变曝光，使定位器能接触比原图更近、更暗的手。

完整公开子集覆盖 7,973 位参与者、31,833 张图像和 38,884 个手框，训练、验证、测试图像分别为 23,941、2,857、5,035 张。以本项目三类检测器初始化单类定位器，训练 10 轮。四类局部分类器使用普通 ImageNet 权重初始化完整 ResNet-18，换上随机初始化的四类输出头，每轮均衡采样 8,192 个裁剪，共训练 12 轮。其余手型和无指令手标为“其他”，部分训练裁剪取自与所有标注手框均不相交的背景。

部署时定位器用 0.20 的置信度阈值提供候选，三类检测器以 0.33 为阈值补充候选。归一化框的宽或高达到 0.20 时，系统把它按原图像素最长边扩成 1.35 倍方框，越界处补灰，缩放到 144×144。局部分类器的最高分须达到 0.62 且属于三种指令之一才输出。远景沿用全图检测。单独评测定位器时，5,035 张测试图上手框 AP50 为 97.50%。直接给四类分类器 6,315 个真值手框时，宏 F1 为 99.25%。[方法参考](https://research.google/blog/on-device-real-time-hand-tracking-with-mediapipe/) · [MediaPipe Hands 论文](https://arxiv.org/abs/2006.10214)

## 摄像头演示

可以直接使用代码仓库附带的三份 TorchScript 权重和相邻的 `metadata.json`。它们分别位于 `runs/augmented/`、`runs/locator/` 和 `runs/roi/`。只做演示时在 `gesture-control` 目录提交 `sbatch serve.sbatch`。从头训练的作业会在评测后直接启动同一服务。在个人电脑将本机端口转发到分配的 5090 节点。命令中的 `LOGIN` 指集群登录地址，`NODE` 指这次分配的计算节点。

```sh
ssh -N -L "127.0.0.1:8765:$NODE:8765" "$LOGIN"
```

用浏览器打开 `http://127.0.0.1:8765/`，输入课程目录下该作业的 `demo-作业号.key` 中的临时口令。授权摄像头，确认检测框随手移动，再开始录制。演示三种指令后结束录制，回看并下载视频。服务仅在该 Slurm 作业的运行期内可用。

## 数据与实现来源

采用 Alexander Kapitanov 等人发布的 HaGRID 手势框标注，以及 Christian Mills 整理的 384p 公开样本。使用官方 ImageNet-1K ResNet-18 参数初始化主干。截取的残差网络参考 He 等人，中心点检测思路参考 Zhou 等人。数据转换、特征融合和检测头、损失、指标、动作状态机与录制界面在本项目中实现。[HaGRID](https://github.com/hukenovs/hagrid) · [384p 数据卡](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) · [HaGRID 数据使用条款](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) · [ResNet](https://arxiv.org/abs/1512.03385) · [ResNet-18 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth) · [Objects as Points](https://arxiv.org/abs/1904.07850)
