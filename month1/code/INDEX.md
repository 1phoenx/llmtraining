# Month 1 作品索引（一页）

主线是 `month1/` 下的字节级因果 Transformer，数据是 Tiny Shakespeare。
代码按模块拆分在 `month1/code/`，实验结果在 `month1/results/` 与 `month1/experiment/`。
`experiments/foldgpu/` 是后续的双向遮盖语言模型加结构头，作为加分展示，不代替这里的文本生成。

## 目录结构

| 内容 | 位置 |
| --- | --- |
| 环境 | `month1/requirements.txt` |
| 数据 | `month1/code/data/input.txt`（Tiny Shakespeare，1,115,394 bytes） |
| 训练入口 | `month1/code/train.py` |
| 验证入口 | `month1/code/validate.py` |
| 生成入口 | `month1/code/generate.py` |
| 未来信息检查 | `month1/code/check_future_leak.py` |
| 共享配置 | `month1/code/config.py` |
| 模型模块 | `embedding.py`、`attention.py`、`mlp.py`、`block.py`、`model.py` |
| 训练流程模块 | `data.py`、`tokenizer.py`、`loss.py`、`backward.py`、`optimizer.py`、`checkpoint.py` |

## 模型配置

- tokenizer：byte（vocab 256）
- 4 层、4 头、d_model 128、FFN 512、context 256
- dropout 0.15、bias=False、tie_weights=True
- 参数量：854,272
- 数据：Tiny Shakespeare，train 1,003,854 bytes / val 111,540 bytes

## 运行结果

| 内容 | 位置 |
| --- | --- |
| 1350 步原始训练 | `month1/results/byte-scaling/`（train 1.9211 / val 2.0263） |
| 2500 步延长训练 | `month1/results/byte-scaling-2500/`（train 1.6498 / val 1.8204） |
| 单一变量实验（学习率） | `month1/experiment/`，见 `EXPERIMENT_PLAN.md` 与 `实验报告.md` |

## 命令

```sh
cd month1/code
../../.venv/bin/python train.py --data data/input.txt --out ../results/<新目录> --steps 2500
../../.venv/bin/python validate.py --data data/input.txt --ckpt ../results/<新目录>/model.pt
../../.venv/bin/python generate.py --data data/input.txt --ckpt ../results/<新目录>/model.pt
../../.venv/bin/python check_future_leak.py --data data/input.txt --ckpt ../results/<新目录>/model.pt --causal yes
```

## 本月读过的论文

待本人填写。这里不代填没有确认过的阅读记录。
