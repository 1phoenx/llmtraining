# foldgpu — 通用小语言模型的蛋白结构能力（Month 1）

一个 ~7.5M 参数的模型，共享一把词表，同时读自然语言和蛋白质序列；之后接结构头，检验能否从序列预测主链。主对照计划是**混合语料 vs 纯蛋白语料**（蛋白 token 数相同）；实际运行没有配平蛋白 token，见下方偏离记录与 `RESULTS.md`。详见 `PREREG.md`（训练前冻结）。

## 目录

| 文件 | 作用 | 状态 |
| --- | --- | --- |
| `PREREG.md` | 假设、臂表、判据、失败条件 | 已冻结 |
| `tokenizer.py` | 291 词表；0–32 与 ESM-2 完全对齐；蛋白 1 残基 1 id；文本 byte 级 | 验证通过 |
| `backbone.py` | ESM-2 8M 同构（6 层/320 宽/20 头/FFN 1280/Pre-LN/RoPE），7,474,531 参数 | 验证通过 |
| `head.py` | 4 块 trunk + θ/τ + SS + 距离分箱头，1.70M 参数 | 验证通过 |
| `torsion.py` | CA ↔ (θ, τ)；精确往返 3e-14 Å，固定键长下限 0.158 Å，旋转不变 1e-13° | 验证通过 |
| `lddt.py` | lDDT/接触/TM；复现 1mbn 的 0.117413 与 (109,236,435,814) | 验证通过 |
| `sstruct.py` | φ/ψ → H/E/C；1MBN 得 80.4% H | 验证通过 |
| `controls.py` | 旋转/打乱/常数基线 | 验证通过（本地 1MBN） |
| `train_mlm.py` | 统一 MLM，三臂，bf16 autocast，断点续训 | 运行中 |
| `finetune.py` | 结构头微调，只换骨干 | 冒烟通过 |
| `eval.py` | lDDT 三档 / TM / 接触 / Q3 / θ,τ MAE / bootstrap CI | 写好，待跑 |
| `fetch.py`、`corpus.py` | 原始下载与语料构建 | 被下面的替代方案取代 |

## 数据（全部在集群侧下载）

| 用途 | 来源 | 规模 | 备注 |
| --- | --- | --- | --- |
| 文本 | TinyStories V2（hf-mirror） | 2.23 GB | 简单英文故事 |
| 蛋白序列 | `bloyal/uniref50-1M`（HF，9 个 parquet） | 100 万条，约 3 亿残基 | 已解码验证为真实 UniRef50 |
| 结构 | `genbio-ai/protein-inverse-folding` CATH-4.2 | 21,668 域（train 18,024 / val 608 / test 1,120） | `{seq, coords{N,CA,C,O}}`，CA 提取 |
| 参照权重 | `biohub/esm2_t6_8M_UR50D` | 31 MB | 作为冻结标尺 |

**为什么不用原计划**：UniRef50 全量（8.6 GB）和 SCOPe ASTRAL（2.34 GB）在此网络下单连接约 12–14 KB/s，需要 8 天到 46 小时。实测 HF 镜像与 RCSB 小文件**并行**可到 600–825 KB/s，因此改用打包在 HF 上的等价数据。这是对 `PREREG.md` 的一处数据源偏离，见下方的偏离记录。

## 训练

- 硬件：**RTX 6000D，85 GB**，208 核，1 TB 内存；torch 2.8.0+cu128
- 吞吐：fp32 195K tok/s → **bf16 约 700K tok/s**（2.5 倍，见下方偏离记录）
- 配置里 mixed / protein 的 `--tokens` 为 4B，text 为 2B；实际有效 token（非 PAD）分别是 34.4 亿、28.5 亿、20.2 亿。三臂约 4.5 小时；结构头微调 4 臂约 50 分钟；评估约 30 分钟
- 断点每 8 分钟原子保存到 `runs/<arm>/ckpt/latest.pt`，SIGTERM 时保存并退出 143

## 运行

```sh
cd /root/autodl-tmp/foldgpu
# 单臂预训练
python train_mlm.py --mix mixed --out ../runs/pre_mixed --tokens 4e9
# 微调（骨干只换这一个参数）
python finetune.py --backbone scratch:../runs/pre_mixed/ckpt/latest.pt --out ../runs/ft_mixed
# 评估
python eval.py --run ../runs/ft_mixed --out ../runs/eval_ft_mixed
```

## 证据映射（Month 1 任务 02/03）

| 要求 | 本实验中的位置 |
| --- | --- |
| 可运行代码与环境 | 本目录；Python 3.12 + torch 2.8.0 |
| 主要组件与 Tensor Shape | 下表 |
| 训练/验证 Loss 曲线 | `runs/pre_*/metrics.jsonl`，`runs/ft_*/metrics.jsonl` |
| 生成结果与分析 | 结构重建 PDB 与 lDDT；序列侧为 MLM 困惑度 |
| 一次对照 | 混合 vs 纯蛋白；计划要求同蛋白 token，实际未配平，见偏离 7 与 `RESULTS.md` |

Tensor 形状（batch 256 × seq 256）：

```
ids [256, 256] → embed → [256, 256, 320]
  → 6 × (RoPE 注意力 + FFN) → [256, 256, 320]
  → MLM 头 → [256, 256, 291] → CE over masked positions
结构头：hidden [B, n, 320] → pair [B, n, n, 64] → 4 块 trunk
  → angles [B, n, 4] (sin/cos θ,τ) + ss [B, n, 3] + dist [B, n, n, 16]
```

## 已知局限

- 预训练有效 token 为混合臂 34.4 亿、纯蛋白臂 28.5 亿、纯文本臂 20.2 亿，远小于 ESM-2（约 10¹¹ 残基），绝对精度低于专精模型是预期
- 8M 容量在文本与蛋白间分摊，混合臂结构精度可能低于纯蛋白臂——这正是 Q2 要测的
- CATH 结构头只用 CA 主链；侧链、全原子不在范围内
- Q3 的二级结构真值由 CA 曲率近似（CATH pickle 只提供 CA 时无法算可靠 φ/ψ），只用于臂间比较
- ESM-2 臂只转移了 42 个按名匹配的矩阵；QKV 的分块布局未合并，README 与日志记录了这一点
- 文本仅 TinyStories，不代表通用自然语言
- 词表不一致使 ESM-2 臂的困惑度不可与自训练臂直接比

## 偏离记录（对照 PREREG.md）

1. **数据源**（2026-11-29）：UniRef50 全量与 SCOPe ASTRAL 因单连接带宽过低（需数百小时）改用 `bloyal/uniref50-1M` 与 CATH-4.2。蛋白序列数与结构域数下降，但都是等价的公开数据；影响是语料多样性降低。
2. **结构切分**：CATH 用其自带 train/val/test（`cath_nodes` 给出每个域的 fold 标签 a.b.c）。已核实三方 **fold 集合两两不相交**（train 1739 折 / val 96 折 / test 125 折，交集全为 0），比原定的 SCOPe superfamily 切分更严格。
3. **精度**（2026-11-29）：首轮误用 fp32，实测 195K tok/s；加 bf16 autocast 后 700K tok/s，约 2.5 倍。重新开始训练。
4. **预算**：配置里 mixed / protein 的 `--tokens` 为 4B，text 为 2B（非原计划的 6–10B），因为 6B 三臂需 6.8 小时，超出 6 小时预算。实际有效 token 见 `results/pretrain/*/summary.json`。
5. **训练轮次**：SCOPe/CATH 上原计划 10 epoch，实测每臂 6 epoch 足够收敛且受 `--max-minutes` 约束。
6. **SS 头标签**（2026-11-29，微调前修复）：初版 `finetune.py` 用 `torch.zeros` 作二级结构标签，SS 头从未被训练，Q3 会退化为多数类比例。改为从 CATH 的 N/CA/C 原子算真实 φ/ψ（H/E/C 规则同 `sstruct.classify`），实测分布 H 40% / E 36% / C 24%。`eval.py` 同步用同一规则作真值，消除训练/评估标签不一致。
7. **蛋白预算未配平**（重要内部效度问题）：PREREG 要求混合臂与纯蛋白臂蛋白 token 相同。实际有效 token 是混合臂 34.4 亿、纯蛋白臂 28.5 亿；混合臂的蛋白 token 没有单独落盘，原先写下的“约 15–17 亿”和“约 1.9 倍”无法从 `results/` 复核。预算不对等使比较存在混杂，不能用来加强结论，也不是预注册的等预算对照。见 `RESULTS.md`。
8. **ESM-2 参照臂无效**：`attn.qkv.weight` 是 `[960,320]` 拼接，ESM-2 权重是分开的三块 `[320,320]`，转移代码跳过了 QKV，注意力随机初始化。该臂 lDDT 0.168 低于乱序控制，不能用它做参照分。待修复项。
9. **单一种子**：各臂只跑了种子 42，没有种子间方差。

## 结果

见 [`RESULTS.md`](RESULTS.md) 与 `results/`（含 loss 曲线 `pretrain_loss.png`、`finetune_loss.png`，逐域 `per_domain.jsonl`，以及 `master.log`）。核心：Q1 局部结构可学、整体折叠不可达；Q2 混合 vs 纯蛋白未检出差异（CI 重叠），不能据此说两种预训练效果相同；乱序控制通过；ESM-2 臂因 bug 作废。
