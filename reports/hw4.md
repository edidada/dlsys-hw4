# HW4 实施恢复点

当前只实施数据与后端基础：CIFAR10读取五个训练批/测试批、归一化float32 NCHW、逐图HWC变换；PTB顺序词表与每行eos、max_lines、列式batchify与截断尾段next-token配对。DataLoader/图像变换复用已验证HW2，原生CPU/CUDA源码与解释器选择复用HW3提交8b12a34。

独立edidada/hw4与hw4.yml，当前CI只运行原数据测试，使用完整公开数据；CIFAR来自[作者页面](https://www.cs.toronto.edu/~kriz/cifar.html)，归档MD5校验；PTB固定wojzaremba/lstm提交76870253cfca069477f06b7056af87f98490b6eb，记录下载SHA256。不代表整个HW4测试或训练通过。

已继续实施Part1：按函数迁移HW2反向拓扑/梯度累加和算子梯度，保持HW4新接口；迁移HW3共享内存视图；前向调整为原生NDArray compact/permute/broadcast与逐轴归约，稳定LogSumExp、Tanh和互为反向的Stack/Split。工作流增加原test_nd_backend.py与固定CPU PyTorch对照。此部分待远端测试，不以AST检查代替验收。

Part3已实施flip/pad、dilate/undilate、im2col卷积前向与Tensor算子组成的输入/权重梯度、NCHW的nn.Conv，复用HW2基础nn模块并保留HW4 BatchNorm2d。83a8b2b/run46320513646原卷积测试92过/1失败/90 CUDA跳过/2训练项未选；唯一失败是尚未实现的ResNet9。卷积及nn.Conv数值梯度/torch对照均通过，但未独立证明二阶导。

00a3c85已补ResNet9及CIFAR训练/评估接口、优化器迁移时保留参数device。课程ResNet9.png内第二次降采样后的层标成32→128，与前层64通道不连接；按顺序使用64→128。待原431946参数/固定输出回归确认。CI在完整数据后运行原一批训练回归，不把一批回归当作完整训练。

RNN/LSTM/Embedding/LanguageModel及完整CIFAR/PTB训练仍待完成，以上实现尚待最终CI。原测试未修改。没有本地课程运行/编译，没有私有评分提交。CUDA运行依然需要GPU，跳过不算通过。
