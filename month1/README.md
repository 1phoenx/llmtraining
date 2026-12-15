# Month 1 · 02 从零训练一个小语言模型

在 CPU 上训练两层字符级自回归 Transformer。Tiny Shakespeare 按文本顺序切成前 90% 训练集、后 10% 验证集。词表只从训练集建立。

## 复跑

从仓库根目录执行。环境为 Python 3.12 和 uv。每次使用新的输出目录，历史结果会保留下来。

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r month1/requirements.txt
mkdir -p month1/data
curl -fLsS https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o month1/data/input.txt
.venv/bin/python month1/train.py --data month1/data/input.txt --out month1/runs/repro-baseline
.venv/bin/python month1/train.py --data month1/data/input.txt --out month1/runs/repro-lower-lr --lr 0.0001
```

每次输出包括配置和源数据 SHA-256、训练和验证损失的 CSV 及曲线、生成样例和本地检查点。

## 在 VS Code 里走读

1. 看 `get_batch`。同一段序列中，目标比输入错开一位。输入与目标都是 `[16, 64]`。
2. 看 `LanguageModel.forward`。词嵌入和位置嵌入相加得到 `[16, 64, 64]`。两个 Transformer 层保持形状，因果掩码阻止注意力读取未来字符。输出头把每个位置映射为一个词表大小的 logits 向量。
3. 看 `batch_loss` 和训练循环。交叉熵把每个位置的 logits 和目标字符 ID 对起来。`backward()` 求梯度，AdamW 的 `step()` 更新权重。
4. 看 `generate`。取末位置的 logits，采样一个字符，再接回序列。输入模型的历史窗口最多 64 个字符。

## 对照实验

问题是同样训练 600 步时，将 AdamW 学习率从 0.001 降为 0.0001，验证损失如何变化。运行前的预期是较小学习率会使短程训练的损失下降较慢。模型、训练与验证划分、训练 token 数、随机种子和评估批次保持一致。用最终验证交叉熵和完整曲线比较，两次生成使用同一提示词与采样种子。

### 2026-11-23 · 主机 CPU 实跑结果

模型有 112,577 个参数，词表有 65 个字符。两组各处理 614,400 个训练 token。

| 运行 | 学习率 | 初始验证损失 | 第 600 步训练损失 | 第 600 步验证损失 |
| --- | ---: | ---: | ---: | ---: |
| [基线](runs/baseline/) | 0.001 | 4.3822 | 2.3308 | 2.3311 |
| [较低学习率](runs/lower-lr/) | 0.0001 | 4.3822 | 2.8241 | 2.8127 |

这次短程运行中，基线的验证损失低约 0.48 nats/字符。生成样例中能看到换行、冒号、空格等剧本形式，也出现了大量不成句的字符组合。结果只覆盖一组随机种子和 600 步，无法据此判断更长训练或其他数据上的学习率表现。

## 2026-12-13 补充：关掉因果掩码

默认训练仍然使用因果掩码。新增开关 `--no-causal`，用于检查去掉因果限制之后发生了什么。
说明、预期和检查结果见 [`修改与对照.md`](修改与对照.md)。作品位置见 [`INDEX.md`](INDEX.md)。
