# Month 1 作品索引（一页）

主线是 `month1/` 下的字节级因果 Transformer（4 层、4 头、d_model 128、854,272 参数），数据是 Tiny Shakespeare。
代码在 `month1/code/`，训练结果在 `month1/results/`，对照实验在 `month1/experiment/`。
`experiments/foldgpu/` 是后续的双向遮盖语言模型加结构头，不代替这里的文本生成。

## 训练、验证、生成入口

都在 `month1/code/` 下运行（脚本之间是平铺 import）：

| 用途 | 命令 |
| --- | --- |
| 训练 | `../../.venv/bin/python train.py --data data/input.txt --out ../results/<新目录> --steps 2500 --lr 8e-4` |
| 验证 | `../../.venv/bin/python validate.py --data data/input.txt --ckpt ../results/<新目录>/model.pt --out ../results/<新目录>/validate.json` |
| 生成 | `../../.venv/bin/python generate.py --data data/input.txt --ckpt ../experiment/baseline/model.pt --causal yes` |
| 未来信息检查 | `../../.venv/bin/python check_future_leak.py --data data/input.txt --ckpt <model.pt> --causal yes --out <future_check.json>` |
| 看一条样本 / 看形状 | `inspect_batch.py`、`trace_shapes.py`（只读） |
| 考核后补充检查 | `../checks/self_check.py`（形状、因果遮罩、梯度各阶段）；说明见 `../checks/给TA的Month1考核更正说明.md` |
| 重画结构图 | `make_architecture.py` → `architecture.png`；`make_mlp_diagram.py` → `mlp.png` |

`train.py` 一次运行写出 `config.json`、`loss.csv`、`loss.png`、`sample.txt`、`model.pt`；`validate.py` 加载 checkpoint 复算并写 `validate.json`。

## 配置、checkpoint、曲线、原始结果

| 内容 | 位置 |
| --- | --- |
| 环境 | `month1/requirements.txt` |
| 数据 | `month1/code/data/input.txt`（1,115,394 bytes，sha256 `86c4e6aa…`；本地保存，不上传） |
| 主要配置 | `month1/code/config.py`；每次运行实际用的值在 `<运行>/config.json` |
| 模型模块 | `embedding.py`、`attention.py`、`mlp.py`、`block.py`、`model.py` |
| 训练流程模块 | `data.py`、`tokenizer.py`、`loss.py`、`backward.py`、`optimizer.py`、`checkpoint.py` |
| checkpoint | `<运行>/model.pt`（权重 + 词表 + 模型配置；本地保存，不上传） |
| 曲线 | `<运行>/loss.csv`（第 0 步起每 50 步一行）和 `<运行>/loss.png` |
| 原始结果 | `<运行>/validate.json`、`sample.txt`；`future_check.json` 在 `results/` 两次运行和 `experiment/baseline` |
| 基线 checkpoint | `month1/results/byte-scaling-2500/model.pt`，与 `month1/experiment/baseline/model.pt` 是同一文件 |
| 报告图表 | `month1/experiment/fig_*.png`，由 `make_figures.py` 生成 |

| 运行 | 步数 | 峰值学习率 | train loss | val loss |
| --- | ---: | ---: | ---: | ---: |
| `results/byte-scaling` | 1350 | 8e-4 | 1.9211 | 2.0263 |
| `results/byte-scaling-2500` = `experiment/baseline` | 2500 | 8e-4 | 1.6498 | 1.8204 |
| `experiment/lr-4e-4` | 2500 | 4e-4 | 1.8105 | 1.9460 |
| `experiment/lr-1.6e-3` | 2500 | 1.6e-3 | 1.5677 | 1.7534 |
| `experiment/lr-8e-5` | 2500 | 8e-5 | 2.2583 | 2.2919 |

损失单位是 nats/byte。

## 改过的一处代码

分词从字符级改为字节级。

- 原来：词表是 `sorted(set(训练集))`，65 个字符，id 是排序后的下标；验证集出现训练集没有的字符就报错。
- 现在：`tokenizer.py` 的 `ByteTokenizer`，id 就是字节值 0..255，词表固定 256，不依赖数据。
- 连带影响：token embedding 从 65×64 变成 256×128；损失单位从 nats/字符 变成 nats/字节，和旧模型的数值不能直接比；随机初始化的损失从约 ln 65 = 4.17 变成约 ln 256 = 5.55（基线第 0 步实测 5.5814）。
- 这处改动没有单独的"预期 → 检查"记录。旧的 2 层模型记录（含原来的 `--no-causal` 修改说明）已删除，仍在远端分支 `origin/cursor/add-month1-materials-d455`；开关本身还在 `train.py`，新模型没有跑过关掉掩码的对照。补充：`../checks/causal_check.py` 在未训练的字节级模型上比较了关遮罩和“只有 block0 无遮罩”的前向结果，这是前向检查，不是训练对照。

## 一次对照实验

峰值学习率对验证损失的影响。只改 `train.py --lr`，模型、数据、batch、context、2500 步、种子全部相同。

- 预期：跑之前写在 `month1/experiment/EXPERIMENT_PLAN.md`。
- 结果：val loss 随学习率单调下降，8e-5 → 1.6e-3 依次为 2.2919、1.9460、1.8204、1.7534。
- 符合预期：8e-5 和 4e-4。不符合：1.6e-3 优于基线，而预期是"不低于基线"。
- 局限：一个种子；`MIN_LR` 固定 8e-5，所以 lr-8e-5 实际是恒定学习率；1.6e-3 是测过的最好值，也是范围边界。
- 位置：`month1/experiment/实验报告.md`（含四张图）、`lr_experiment_log.txt`、`run_lr_experiment.sh`；`aborted-*` 是未完成运行的过程记录。

## 本月读过的论文

待本人填写。这里不代填没有确认过的阅读记录。
