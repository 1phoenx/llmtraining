"""从已落盘的日志核对训练/验证损失方向，以及 foldgpu 的训练预算数字。

不训练、不改文件。混合臂的蛋白 token 数没有单独记录，本脚本只报告日志里实际有的计数。

用法：python month1/checks/log_check.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
EXP = ROOT / "month1" / "experiment"
FOLD = ROOT / "experiments" / "foldgpu"


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


print("=== month1 学习率实验：train 与 val ===")
print("每个运行 51 个记录点（step 0 起每 50 步）。train − val 为负表示训练损失更低。")
print()
final_gaps = []
for name in ["lr-8e-5", "lr-4e-4", "baseline", "lr-1.6e-3"]:
    rows = load_csv(EXP / name / "loss.csv")
    n = len(rows)
    train_lt = sum(float(r["train_loss"]) < float(r["val_loss"]) for r in rows)
    higher = [
        (int(r["step"]), float(r["train_loss"]), float(r["val_loss"]))
        for r in rows
        if float(r["train_loss"]) > float(r["val_loss"])
    ]
    last = rows[-1]
    train = float(last["train_loss"])
    val = float(last["val_loss"])
    gap = train - val
    final_gaps.append(gap)
    print(f"{name}: 记录点 {n}，train < val 的点数 {train_lt}/{n}，train > val 的点数 {len(higher)}")
    if higher:
        for step, tr, va in higher:
            print(f"  step {step}: train {tr:.4f}  val {va:.4f}  train−val {tr - va:.4f}")
    print(f"  第 {last['step']} 步: train {train:.4f}  val {val:.4f}  train−val {gap:.4f}")
    print()

print(f"第 2500 步 train − val 范围: {min(final_gaps):.4f} 到 {max(final_gaps):.4f}")
print("报告里括号中的 −0.034 到 −0.186 与上式四舍五入一致；负号表示 train 低于 val。")
print()

print("=== foldgpu 预训练预算 ===")
print("PREREG.md 计划：A2/P2 蛋白 token 各 1.0e10，种子 42 与 43。")
print("README.md 偏离 4：配置里 mixed / protein 的 --tokens 为 4B，text 为 2B（非原计划的 6–10B）。")
print("config.json 里 --tokens：mixed/protein 为 4e9，text 为 2e9。")
print()
for arm in ["pre_mixed", "pre_protein", "pre_text"]:
    summary = json.loads((FOLD / "results" / "pretrain" / arm / "summary.json").read_text())
    config = json.loads((FOLD / "results" / "pretrain" / arm / "config.json").read_text())
    print(
        f"{arm}: planned --tokens {config['tokens']:.0f}，planned_steps {config['planned_steps']}，"
        f"实际 steps {summary['steps']}，有效 token {summary['tokens']}，seed {config['seed']}"
    )
print()
print("train_mlm.py 的 tokens_seen 只计非 PAD，所以有效 token 低于名义 4B。")
print("metrics.jsonl / summary.json 只记录总有效 token，没有把混合臂拆成蛋白 token 与文本 token。")
print("原先写下的「混合臂蛋白部分约 15–17 亿」和「约 1.9 倍」无法从 results/ 复核。")
print()

print("=== foldgpu 留出集 lDDT-1Å ===")
results = json.loads((FOLD / "results" / "results.json").read_text())
for row in results:
    if row["arm"] in ("ft_mixed", "ft_protein"):
        print(
            f"{row['arm']}: {row['lddt_1A']:.4f} "
            f"[{row['lddt_1A_lo']:.3f}, {row['lddt_1A_hi']:.3f}]  n={row['n_domains']}"
        )
print("两个 95% CI 几乎完全重叠。PREREG 的 Q2 判据是差值 CI 不含 0；本次没有计算差值 CI。")
print("CI 重叠只能说明未检出差异，不能推出两种预训练效果相同。")
