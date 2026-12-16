# Month 1 项目导读与自查地图

> 建议按本页从上到下读。你不需要一开始读懂每个函数：先弄清楚项目做什么，再沿着“数据怎么进来、模型怎么处理、训练如何更新、结果如何判断”找到对应代码。

## 1. 这个项目在做什么

项目有两个相关但不同的实验：

1. **`foldgpu`：训练和评估模型。** 先让一个小型 Transformer 阅读文本或蛋白质序列，通过遮盖词预测进行预训练；然后接上结构预测头，根据蛋白质序列预测主链结构相关量。
2. **`1mbn`：检查数据读取与评分是否可信。** 它用肌红蛋白 1MBN 检查 PDB 文件能否读回、坐标旋转后评分是否不变、把坐标错配后分数是否下降。它不是训练入口。

一句话概括 `foldgpu`：

```text
文本/蛋白序列 → token ID → Transformer 表示 → 遮盖 token 预测
蛋白序列       → token ID → Transformer 表示 → 结构头 → 角度/二级结构/距离
```

## 2. 第一次打开代码，先看这四个文件

| 顺序 | 文件 | 用一句话理解 |
|---|---|---|
| 1 | [`tokenizer.py`](tokenizer.py) | 把氨基酸或文本变成模型能处理的整数 ID。 |
| 2 | [`train_mlm.py`](train_mlm.py) | 采样训练数据、遮住一部分 token、计算预测误差并更新预训练模型。 |
| 3 | [`backbone.py`](backbone.py) | Transformer 主干：把 token ID 变成包含上下文信息的向量。 |
| 4 | [`head.py`](head.py) 与 [`finetune.py`](finetune.py) | 结构头把向量变成结构预测；微调程序用实验结构作为答案来训练它。 |

想看最终怎么评估，再读 [`eval.py`](eval.py)。想了解结果和限制，读 [`RESULTS.md`](RESULTS.md) 与 [`PREREG.md`](PREREG.md)。

## 3. 从输入到答案：一步一步看数据

### 第一步：把原始内容变成 token

**位置：** `tokenizer.py`；数据采样在 `train_mlm.py` 的 `Corpus.sample_protein()` 和 `Corpus.sample_text()`。

蛋白质序列例如 `MKT...` 会变成整数序列，一个氨基酸残基对应一个 token。文本则按字节编码。整数 ID 是查表的索引，本身不代表氨基酸之间的距离或大小。

### 第二步：预训练时遮住一些 token

**位置：** `train_mlm.py` 的 `mask_batch()`。

程序随机挑选约 15% 的位置，把原 token 遮住（少量位置会换成随机 token）。模型看到被处理后的序列，要猜回原 token。只有被挑中的位置参与 Loss 计算。这种从输入本身造答案的训练方式叫 **MLM（Masked Language Modeling，遮盖语言模型）**。

例子：

```text
原序列：  M K T A L
模型输入：M <mask> T A L
训练答案：  K
```

### 第三步：Transformer 把 ID 变成上下文向量

**位置：** `backbone.py` 的 `Backbone.forward()`、`Block.forward()` 和 `Attention.forward()`。

Embedding 查表，把每个 ID 变成 320 个数组成的向量。模型内部的主要形状可读作：

```text
输入 ID             [B, N]
上下文向量          [B, N, 320]
MLM 对每个词表项打分 [B, N, 291]
```

`B` 是一批里有多少条序列，`N` 是序列长度。这里的 Attention 是**双向**的：预测被遮住的位置时，左右两边的上下文都可用。

- **Attention（注意力）**：让每个位置按相关程度读取序列中其他位置的信息。
- **MLP/FFN**：对每个位置的向量做扩张、非线性变换、再投影回原维度。
- **Residual（残差连接）**：把子层输出加回原向量，代码形式类似 `x = x + layer(x)`。
- **LayerNorm**：稳定每个位置的特征数值范围，帮助训练。

这些操作在 `backbone.py` 的 `Block` 中组合，重复 6 层。

### 第四步：计算 Loss，再更新参数

**位置：** `train_mlm.py` 的训练循环；结构微调对应 `finetune.py` 的训练循环。

**Loss（损失）**是模型答案与训练答案之间的误差。程序执行：

```text
预测 → 计算 Loss → loss.backward() 算出各参数的梯度 → AdamW 更新参数
```

梯度表示“参数往哪个方向改，Loss 会下降”。梯度裁剪限制一次更新的幅度；`lr_at()` 让学习率先 warmup 再逐渐下降。每一步的数据量可从 `--batch` 与 `--seq-len` 看：预训练名义输入 token 数约为 `batch × seq_len`，但 MLM 只在被遮盖的位置计算预测误差。

预训练 checkpoint 默认保存模型、优化器和随机数状态，因此中断后能继续训练。训练过程的 Loss、学习率和累计 token 写入运行目录下的 `metrics.jsonl`。

## 4. 第二阶段：从序列预测结构

**位置：** 结构目标在 `finetune.py` 的 `build_batch()` 构建，预测头在 `head.py` 的 `StructureHead`，总误差在 `structure_loss()` 组合。

微调时，输入是蛋白质氨基酸序列；CATH 实验结构提供监督答案。代码用同一个窗口裁切序列和结构标签，避免“第 i 个氨基酸对错第 i 个结构标签”。

结构头预测三类信息：

| 预测 | 直观含义 | 输出形状（示意） |
|---|---|---|
| `theta`、`tau` | 描述主链局部转弯的角度；用角度重建 Cα 主链轨迹。 | `[B, N]` 中的角度通道 |
| `ss` | 每个残基属于螺旋 H、折叠 E 或其他 C。 | `[B, N, 3]` |
| `dist` | 两个残基之间距离属于哪个区间。 | `[B, N, N, 16]` |

**为什么有多个 Loss？** 角度、二级结构和残基距离是不同问题，所以分别计算误差，再加权合成总 Loss。角度是周期量（例如接近 `π` 和 `-π` 的角度实际很接近），代码用 `1 - cos(预测角 - 真值角)` 来比较。无效或超出距离范围的残基对不参与距离 Loss。

## 5. 验证、测试和生成分别是什么

**位置：** `finetune.py` 的 `evaluate()` 与主循环、`eval.py`。

- **训练集**提供答案并产生参数更新。
- **验证集（validation）**在训练过程中检查模型表现，并选择当前最好的 checkpoint。`model.eval()` 切换验证模式，`torch.no_grad()` 关闭梯度计算；验证不会更新参数。
- **测试集（test）**留到训练结束后做最终评估，不用于选每轮 checkpoint。
- **结构生成/重建**：模型预测角度后，`torsion.py` 把角度还原为 Cα 坐标；`eval.py` 将预测结构与实验坐标比较。

不要只看训练 Loss 是否下降。训练 Loss 下降说明模型在拟合训练题；验证 Loss 和结构指标才帮助判断它对没参与当前更新的数据是否也有效。

## 6. Month 1 的七个自查问题：去哪里找答案

| 自查问题 | 建议打开的位置 | 阅读提示 |
|---|---|---|
| 1. 模型在预测什么？输入和目标是什么？ | `train_mlm.py:mask_batch()`；`finetune.py:build_batch()`；`head.py:StructureHead` | 先找输入 token，再找被遮盖 token 或结构标签；确认模型要输出什么。 |
| 2. 数据怎样经过模型？ | `tokenizer.py` → `backbone.py` → `head.py` | 对照上面的形状图。Embedding 是查表，Attention 汇集上下文，MLP 做特征变换。 |
| 3. 模型怎样更新？ | `train_mlm.py` / `finetune.py` 中 `backward()`、`optimizer.step()` | `backward()` 算梯度；`step()` 真正改参数。验证阶段没有这两步。 |
| 4. 一次更新用了多少数据？ | `train_mlm.py` 的 `--batch`、`--seq-len`、`per_step`；`finetune.py` 的相同参数 | 区分“输入 token 数”和“实际参与 Loss 的目标数”；MLM 只监督抽中的位置。 |
| 5. 怎样知道模型在学习？ | 运行产物 `metrics.jsonl`；`finetune.py:evaluate()`；`eval.py` | 看训练和验证 Loss、lDDT 等指标，并查看结构重建结果。`eval()` 是验证模式，不是更新参数。 |
| 6. 实验支持什么结论？ | `PREREG.md`、`RESULTS.md`、两个实验 README | 对照 baseline、实际改变的变量、结果和限制一起看。结果文件说明混合臂与纯蛋白臂的蛋白 token 预算没有配平，结论要保留这个限制。 |
| 7. 结果异常时怎样检查？ | `../1mbn/audit_loader.py`、`evaluate.py`、`verify.py`；`RESULTS.md` | 先检查输入是否读对，再查标签、预测、评分和权重。1MBN 的旋转与随机错配 controls 是检查评分流程的例子。 |

### baseline 和对照，用最简单的话说

- **Baseline（基线）**：用来比较的起点或参照结果。没有它，就难判断新结果算好还是差。
- **对照实验**：尽量固定其他条件，只改变一个因素，再比较结果。
- **Control（控制样例）**：刻意构造应该得到已知结果的输入。例如，把整个结构刚体旋转，距离不变，几何评分应基本不变；将坐标随机配给错误残基，评分应降低。

`1mbn` 的评分实验还说明：一个语言模型这次没交出可解析的 PDB，只能得出“这一次输出不可评分”，不能由一个样本推论所有模型都不会预测结构。

## 7. 结果文件和复核证据在哪里

| 想查看 | 位置 |
|---|---|
| 训练假设和预先约定的判断方式 | [`PREREG.md`](PREREG.md) |
| 结果、偏离项、解释和已知局限 | [`RESULTS.md`](RESULTS.md)、[`README.md`](README.md) |
| 运行时配置、训练/验证曲线 | 运行输出目录中的 `config.json`、`metrics.jsonl`、checkpoint；各次输出目录可能不随 Git 仓库一起提供 |
| 1MBN 坐标读取、旋转、错配及评分细节 | [`../1mbn/README.md`](../1mbn/README.md) |

## 8. 推荐阅读顺序

1. 读本页第 1–3 节，弄清 MLM 的输入、预测和参数更新。
2. 打开 `train_mlm.py` 的 `mask_batch()` 与 `main()`，只追踪一个训练步骤。
3. 打开 `backbone.py` 的 `Backbone.forward()` 和 `Block.forward()`，对照形状图看向量如何变化。
4. 再读第 4–5 节，然后查看 `head.py` 的三个输出和总 Loss。
5. 最后读 `RESULTS.md` 与 `../1mbn/README.md`，练习区分结果、对照证据和结论限制。

