# 基于目标检测的手势操控

摄像头前张开手掌，阅读卡翻到下一页；握拳返回上一页；竖起拇指切换当前页的收藏状态。浏览器显示检测框、置信度和操作结果，也可以把画面录成视频。推理在单张 RTX 5090 上执行。

## 实测结果

训练、验证、测试各含 5,502、662、1,189 张图像，人员互不重叠。三组均训练 24 轮。表中最后一列统计没有三种指令手势、但出现了超过阈值预测的测试照片。

| 训练方案 | 验证 mAP50 | 测试 mAP50 | 测试精确率 | 测试召回率 | 负例图误检 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 直接相加，无增强 | 94.54% | 92.07% | 88.00% | 88.96% | 76 / 356 |
| 直接相加，有增强 | 98.60% | 97.25% | 94.60% | 94.60% | 39 / 356 |
| 空间门控，有增强 | 98.50% | 97.09% | 96.80% | 90.76% | 23 / 356 |

验证集选中了有增强的直接相加模型。门控版在其验证集阈值下误检较少，测试召回率也较低。本次每组只运行一个种子。仓库中的 TorchScript 和元数据可直接用于演示。[分项指标与权重校验值](results.json) · [基线到改写版本的 Git 差异](https://github.com/yixuwang06/aiml/compare/b158a75...6836421)

## 复现实验

训练和推理依赖 Python、PyTorch、NumPy 和 Pillow。使用支持 RTX 5090 的 CUDA 版 PyTorch。这个工程的 Slurm 脚本面向课程使用的 Students 分区，申请四小时、一张 RTX 5090、四个 CPU 核和 16 GiB 内存。

```sh
cd gesture-control
sbatch gesture.sbatch
```

作业先下载并校验两个输入文件，再根据 HaGRID 的人员标识建立训练、验证和测试清单。同一个人只会出现在一个划分内。训练程序评估三组模型：关闭增强的直接相加基线、开启增强的直接相加模型、开启相同增强的空间门控模型。两种增强模型共享拆分、训练轮数和原有层的初始化。每组按验证集 mAP@0.5 选轮次，按验证集 F1 定置信度阈值。测试输出保存在 `runs/augmented/`、`runs/baseline/` 和 `runs/gated/`。部署只比较两种增强模型的验证集 mAP50，平局用直接相加模型，选择结果记录于 `runs/selected.txt`。在空的运行目录重训，以免覆盖已有权重。

| 文件 | 用途 |
| --- | --- |
| `fetch_inputs.py`、`data_prep.py` | 断点下载、文件哈希校验、按人划分、生成归一化手框 |
| `model.py`、`train.py` | 网络、目标生成、训练、按类 AP50 评估和 TorchScript 导出 |
| `select_model.py` | 对齐训练设置，以验证集结果选择部署模型 |
| `evidence.py` | 统计非指令手势的单帧误检，绘制预测与标注对照，检查 HTTP 指令链路 |
| `demo_server.py`、`demo.html` | 摄像帧推理、动作防重复触发、阅读卡界面和本人视频录制 |

## 从基线到门控模型

原版在 1/8 分辨率上直接相加浅层特征 F 和上采样后的深层特征 C。新版本把两路各 64 通道的结果拼接，用 1×1 卷积得到逐位置权重 g = 2·sigmoid(conv([F,C]))，再计算 (2−g)·F + g·C。门控卷积零初始化，使训练开始时 g = 1。用同一训练入口的 `--fusion sum` 和 `--fusion gated` 切换结构，检查点记录结构选择，旧检查点默认使用 sum。`test_fusion.py` 在 5090 上检查起始输出相等、梯度可达，以及新增的 129 个参数。

控制端原先逐帧取最高置信度框。当前接口 `HandTracker.choose` 先按框的位置和大小关联同一只手，再把选中手势交给防抖状态机。HTTP 输出中的 `tracking.selected` 指向参与控制的检测框。运行 `python test_tracking.py -v` 可检验双手分数交替、遮挡及接管行为。

## 摄像头演示

当前训练作业完成后会自动启动推理服务。已有选中模型的 `detector.ts`、`metadata.json` 和 `runs/selected.txt` 时，也可以在需要演示时手动运行 `sbatch serve.sbatch`。在个人电脑将本机端口转发到本次 Slurm 分配的 5090 节点。命令中的 `LOGIN` 指集群登录地址，`NODE` 指这次分配的计算节点。

```sh
ssh -N -L "127.0.0.1:8765:$NODE:8765" "$LOGIN"
```

用浏览器打开 `http://127.0.0.1:8765/`，输入课程目录下该作业的 `demo-作业号.key` 中的临时口令。授权摄像头，确认检测框随手移动，再开始录制。演示三种指令后结束录制，回看并下载视频。服务仅在该 Slurm 作业的运行期内可用。

## 数据与实现来源

采用 Alexander Kapitanov 等人发布的 HaGRID 手势框标注，以及 Christian Mills 整理的 384p 公开样本。使用官方 ImageNet-1K ResNet-18 参数初始化主干。截取的残差网络参考 He 等人，中心点检测思路参考 Zhou 等人。数据转换、特征融合和检测头、损失、指标、动作状态机与录制界面在本项目中实现。[HaGRID](https://github.com/hukenovs/hagrid) · [384p 数据卡](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) · [HaGRID 数据使用条款](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) · [ResNet](https://arxiv.org/abs/1512.03385) · [ResNet-18 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth) · [Objects as Points](https://arxiv.org/abs/1904.07850)
