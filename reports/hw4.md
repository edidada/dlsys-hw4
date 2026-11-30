# HW4 实施与验收状态

截至 2026-11-30，源码实现提交为 `2c0eac6616da73c32c1ddd4a0d2334b5a742c0ec`，工作流准备版本为 `f82fde4eca304c8902eb9e6f9ed221eef5cd18f7`。原测试和 notebook 未修改；本地没有编译或运行课程代码。

已实现 CIFAR10/PTB 数据管道、原生 NDArray 后端与自动微分、稳定 LogSumExp/Tanh/Sigmoid、Stack/Split、flip/pad/dilate/undilate、im2col 卷积及其 Tensor 梯度、nn.Conv 和 ResNet9。ResNet9 图中第二次降采样前的通道标注不能与前层连接，实现采用 64→128。

已实现 RNNCell/RNN、LSTMCell/LSTM、Embedding、LanguageModel，以及完整 epoch 的 CIFAR/PTB 训练和评估接口。PTB 使用 hidden.detach 截断跨批计算图，保留尾段 next-token，按 token 加权指标，并支持全局梯度范数裁剪。Embedding 按课程接口使用 one-hot 投影。

## 已取得的远端证据

- 原 ND 后端测试 59 通过、59 CUDA 跳过；卷积模型测试 93 通过、90 CUDA 跳过；序列模型测试 736 通过、736 CUDA 跳过。数据下载之后的训练回归尚未完成，不能从这些数字推断训练验收。
- 最终准备版本的 run [46426259202](https://github.com/edidada/dlsys-hw4/actions/runs/46426259202) 独立 CPU job 已成功。原始 JSON 确认三个非方形卷积的非均匀 VJP/混合二阶导数与 PyTorch 对照、极值 Sigmoid 前反向、RNN/LSTM 分段续接、PTB 尾批与 SGD/Adam 全局裁剪通过。完整 run 的 cpu job 仍在下载数据。
- 原始日志、JSON 和 SHA256 保存在 langnote 的 `courses/lab-reports/CMU10414-hw4-evidence/`；最终版本独立检查目录为 `independent-final-46426259202`。

## 仍待验收

完整数据一轮诊断 run [46424459740](https://github.com/edidada/dlsys-hw4/actions/runs/46424459740) 仍在运行：CIFAR 下载、RNN/LSTM 训练。其配置是诊断用途，不能作为官方 notebook 同配置或多轮收敛的证据。

`hw4-notebook-training.yml` 已准备官方示例配置，但尚未启动：CIFAR 10 轮、Adam .001、weight decay .001、batch128；PTB 两层 RNN、embedding30、hidden10、batch16、seq_len1、SGD4、一轮，无额外 clip。原 notebook 的评估对象是训练集，工具另存 `notebookTrainEvaluation`，并单列完整测试集指标。优化器跨 epoch 保持，逐轮保存训练/测试指标及更新步数。

尚需完成原数据测试、原 CIFAR/PTB 训练回归、诊断训练、官方示例训练，以及真实 CUDA 设备上的测试与性能测量。CUDA 编译或跳过不能证明 GPU 运行通过。没有提交私有评分；HW4 尚未整体验收。
