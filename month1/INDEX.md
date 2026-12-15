# Month 1 作品索引（一页）

主线是本地 `month1/`：两层字符级因果 Transformer，数据是 Tiny Shakespeare。
`experiments/foldgpu/` 是后续的双向遮盖语言模型加结构头，作为加分展示，不代替这里的文本生成。

## 训练、验证、生成入口

- 训练：`python month1/train.py --data month1/data/input.txt --out month1/runs/<新目录>`
- 验证：`train.py` 里的 `evaluate`，训练中每 100 步记录一次训练损失和验证损失
- 生成：`train.py` 里的 `generate`，结果写到该次运行的 `sample.txt`
- 默认使用因果掩码。`--no-causal` 关掉因果掩码，这是 2026-12-13 补上的实现修改

## 配置、checkpoint、曲线、原始结果

| 内容 | 位置 |
| --- | --- |
| 环境 | `requirements.txt` |
| 数据 | `data/input.txt` |
| 基线 lr 0.001，600 步 | `runs/baseline/`：`config.json`、`loss.csv`、`loss.png`、`sample.txt`、`model.pt` |
| 较低学习率 lr 0.0001，600 步 | `runs/lower-lr/` |
| 100 步短跑，数据与基线相同 | `runs/my-english-100/`，不是换了英语语料 |
| 同环境因果复跑，2026-12-13 | `runs/causal-repro/` |
| 关掉因果掩码，2026-12-13 | `runs/no-causal/`，另有 `future_check.json` |
| 未来信息检查脚本 | `check_future_leak.py` |
| 原对照说明 | `README.md` |
| 实现修改说明 | `修改与对照.md` |

## 改过的一处实现

关掉因果掩码。预期是：前面的位置能看到右边的字符，而右边那个字符正是该位置要预测的下一个字符，所以验证损失会异常变低；这不等于生成变好。
结果见 `修改与对照.md`。

## 一次对照实验

学习率 0.001 对 0.0001，只改 `--lr`。第 600 步验证损失分别是 2.3311 和 2.8127。
局限：一个种子，只训练 600 步。

## 本月读过的论文

待本人填写。这里不代填没有确认过的阅读记录。
