# Month 1 考核后的补充检查

针对 TA 反馈中的隐藏维度与词表输出维度、因果遮罩、梯度记录、梯度清零和梯度裁剪，用未训练的字节级模型（seed 42）逐步打印。

checkpoint（`month1/**/model.pt`）按 `.gitignore` 不上传，本次运行也没有加载训练后的权重，所以这里用未训练模型。`shapes_check.py` 和 `causal_check.py` 支持 `--ckpt`，拿到训练后的 `model.pt` 可以重跑。因果性由遮罩结构决定；未训练模型里泄漏的数值很小，只用来判断“变没变”，不代表训练后的幅度。训练后的字节级基线已有记录：`month1/experiment/baseline/future_check.json`，全因果时改位置 40，之前位置 logits 最大变化 0.0。

`causal_check.py` 和 `gradient_observe.py` 需要本地文件 `month1/code/data/input.txt`（sha256 `86c4e6aa…2dc565ed`）。该文件不随仓库上传。

在仓库根目录运行：

```sh
python month1/checks/self_check.py
python month1/checks/log_check.py
```

| 脚本 | 检查内容 | 本次结果 |
| --- | --- | --- |
| `shapes_check.py` | 输入到 LM head 的形状 | final norm `(32, 256, 128)`，logits `(32, 256, 256)` |
| `causal_check.py` | 改位置 40，比较之前位置的 logits | 全因果 0；block0 无遮罩、其余因果 0.00521978；取消权重共享后仍为 0.00521978 |
| `gradient_observe.py` | `zero_grad` / `backward` / 裁剪 / `step` 前后的 `.grad` 与参数 | 见 `gradient_observe_output.txt` |
| `log_check.py` | 学习率实验的 train/val 方向，以及 foldgpu 日志里的预算数字 | 第 2500 步 train 低于 val；混合臂蛋白 token 数没有单独落盘 |

保存的输出：

- `shapes_check_output.txt`
- `causal_check_output.txt`
- `gradient_observe_output.txt`
- `self_check_output.txt`
- `log_check_output.txt`

结论：

- 最终输出是 `(32, 256, 256)`，最后一维是词表大小 256；128 是隐藏维。
- 只要前面有一层没有因果遮罩，未来信息就会经残差流进入早期位置，后面的因果遮罩挡不住。取消 embedding 与 LM head 的权重共享后泄漏不变，所以泄漏不是共享权重造成的。
- `backward` 写入 `.grad`，不改参数；裁剪按比例缩小 `.grad`，不清掉它，也不改参数；`optimizer.step` 改参数，不清掉 `.grad`；`zero_grad` 把 `.grad` 设为 `None`。不清零时 `backward` 会累加梯度。`torch.no_grad()` 关闭的是梯度记录，与 `zero_grad`、裁剪不同。

给 TA 的书面更正见 [`给TA的Month1考核更正说明.md`](给TA的Month1考核更正说明.md)。
