# 基于目标检测的手势操控

摄像头前张开手掌，阅读卡翻到下一页；握拳返回上一页；竖起拇指切换当前页的收藏状态。浏览器显示检测框、置信度和操作结果，也可以把画面录成视频。推理在单张 RTX 5090 上执行。

## 复现实验

训练和推理依赖 Python、PyTorch、NumPy 和 Pillow。使用支持 RTX 5090 的 CUDA 版 PyTorch。这个工程的 Slurm 脚本面向课程使用的 Students 分区，申请四小时、一张 RTX 5090、四个 CPU 核和 16 GiB 内存。

```sh
cd gesture-control
sbatch gesture.sbatch
```

作业先下载并校验两个输入文件，再根据 HaGRID 的人员标识建立训练、验证和测试清单。同一个人只会出现在一个划分内。训练程序分别运行带数据增强的模型和关闭增强的对照，两组使用同一份划分和初始化。每组按验证集 mAP@0.5 选轮次，按验证集 F1 定置信度阈值。测试输出保存在 `runs/augmented/` 和 `runs/baseline/`。在空的运行目录重训，以免覆盖已有权重。

| 文件 | 用途 |
| --- | --- |
| `fetch_inputs.py`、`data_prep.py` | 断点下载、文件哈希校验、按人划分、生成归一化手框 |
| `model.py`、`train.py` | 网络、目标生成、训练、按类 AP50 评估和 TorchScript 导出 |
| `evidence.py` | 统计非指令手势的单帧误检，绘制预测与标注对照，检查 HTTP 指令链路 |
| `demo_server.py`、`demo.html` | 摄像帧推理、动作防重复触发、阅读卡界面和本人视频录制 |

## 摄像头演示

当前训练作业完成后会自动启动推理服务。已有 `runs/augmented/detector.ts` 和 `metadata.json` 时，也可以在需要演示时手动运行 `sbatch serve.sbatch`。在个人电脑将本机端口转发到本次 Slurm 分配的 5090 节点。命令中的 `LOGIN` 指集群登录地址，`NODE` 指这次分配的计算节点。

```sh
ssh -N -L "127.0.0.1:8765:$NODE:8765" "$LOGIN"
```

用浏览器打开 `http://127.0.0.1:8765/`，输入课程目录下该作业的 `demo-作业号.key` 中的临时口令。授权摄像头，确认检测框随手移动，再开始录制。演示三种指令后结束录制，回看并下载视频。服务仅在该 Slurm 作业的运行期内可用。

## 数据与实现来源

采用 Alexander Kapitanov 等人发布的 HaGRID 手势框标注，以及 Christian Mills 整理的 384p 公开样本。使用官方 ImageNet-1K ResNet-18 参数初始化主干。截取的残差网络参考 He 等人，中心点检测思路参考 Zhou 等人。数据转换、特征融合和检测头、损失、指标、动作状态机与录制界面在本项目中实现。[HaGRID](https://github.com/hukenovs/hagrid) · [384p 数据卡](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) · [HaGRID 数据使用条款](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) · [ResNet](https://arxiv.org/abs/1512.03385) · [ResNet-18 权重](https://download.pytorch.org/models/resnet18-f37072fd.pth) · [Objects as Points](https://arxiv.org/abs/1904.07850)
