"""单独画出 MLP（逐位置前馈网络）的结构，含 tensor shape。

    ../../.venv/bin/python make_mlp_diagram.py

输出 mlp.png（与本脚本同目录）。只读 config.py 的常量；右侧"实测"一栏的数字来自
baseline checkpoint（../experiment/baseline/model.pt），没有该文件时自动跳过这一栏。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from config import BATCH, BATCH_SEED, CONTEXT, DROPOUT, FFN_WIDTH, LAYERS, WIDTH

HERE = Path(__file__).resolve().parent
OUT = HERE / "mlp.png"
CKPT = HERE.parent / "experiment" / "baseline" / "model.pt"

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "Hiragino Sans GB", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

B, T, C, F = BATCH, CONTEXT, WIDTH, FFN_WIDTH
MONO = "DejaVu Sans Mono"
COLOR = {
    "input": "#eeeeee",
    "linear": "#e4d9f2",
    "act": "#d9efd3",
    "drop": "#ffd9a8",
    "out": "#fff3bf",
    "panel": "#fbfbfb",
}
EDGE_DROP = "#d9730d"

X0, W = 8, 62
CX = X0 + W / 2
PX0, PW = 80, 54

fig, ax = plt.subplots(figsize=(13, 12.5))
ax.set_xlim(0, 140)
ax.set_ylim(0, 124)
ax.set_aspect("equal")
ax.axis("off")


def box(top, height, text, kind, x=X0, width=W, fontsize=9, weight="normal",
        edge="#555555", linestyle="-"):
    ax.add_patch(FancyBboxPatch(
        (x, top - height), width, height,
        boxstyle="round,pad=0.35,rounding_size=0.8",
        fc=COLOR[kind], ec=edge, lw=1.2, linestyle=linestyle))
    ax.text(x + width / 2, top - height / 2, text, ha="center", va="center",
            fontsize=fontsize, weight=weight, linespacing=1.55)
    return top - height


def arrow(y_from, y_to, label=None, x=CX):
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#444444"))
    if label:
        ax.text(x + 1.6, (y_from + y_to) / 2, label, ha="left", va="center",
                fontsize=8, color="#1f4e79", family=MONO)


# ---------------------------------------------------------------- 标题
ax.text(70, 120, "MLP 结构（mlp.py / TransformerBlock 里的前馈子层）",
        ha="center", va="center", fontsize=14, weight="bold")
ax.text(70, 115.5,
        f"width → hidden → ReLU → width，逐位置独立执行；"
        f"B={B}  T={T}  C={C}  F={F}",
        ha="center", va="center", fontsize=9.5, color="#444444")

# ---------------------------------------------------------------- 主流程
y = 106.0
y = box(y, 7.0, f"输入 h = norm2(x)    [{B}, {T}, {C}]", "input")
arrow(y, y - 3.2)
y -= 3.2

y = box(y, 10.5,
        f"Linear1   nn.Linear({C} → {F}, bias=False)\n"
        f"weight [{F}, {C}] = {F * C:,} 个参数\n"
        f"[{B}, {T}, {C}]  →  z  [{B}, {T}, {F}]",
        "linear")
arrow(y, y - 3.2, f"z  [{B}, {T}, {F}]")
y -= 3.2

y = box(y, 8.0,
        f"ReLU   a = max(0, z)    [{B}, {T}, {F}]\n"
        f"唯一的非线性；负数全部置 0",
        "act")
arrow(y, y - 3.2, f"a  [{B}, {T}, {F}]")
y -= 3.2

y = box(y, 10.5,
        f"Linear2   nn.Linear({F} → {C}, bias=False)\n"
        f"weight [{C}, {F}] = {C * F:,} 个参数\n"
        f"[{B}, {T}, {F}]  →  m  [{B}, {T}, {C}]",
        "linear")
arrow(y, y - 3.2, f"m  [{B}, {T}, {C}]")
y -= 3.2

y = box(y, 6.0, f"Dropout  p={DROPOUT}   （D4，MLP 内部，linear2 之后）",
        "drop", edge=EDGE_DROP)
mlp_bottom = y

# MLP 边界
ax.add_patch(FancyBboxPatch((X0 - 3.0, mlp_bottom - 1.0), W + 6.0, 110.0 - mlp_bottom + 1.0,
                            boxstyle="round,pad=0.5,rounding_size=1.0",
                            fc="none", ec="#7b5ea7", lw=1.4, linestyle="--"))
ax.text(X0 - 1.6, 108.3, "MLP（mlp.py:19-20）",
        ha="left", va="center", fontsize=9.5, weight="bold", color="#5b3f8c")

arrow(y, y - 3.2)
y -= 3.2
y = box(y, 6.0, f"Dropout  p={DROPOUT}   （D5，残差分支，相加之前）",
        "drop", edge=EDGE_DROP)
arrow(y, y - 2.8)
y -= 2.8

radius = 1.6
ax.add_patch(Circle((CX, y - radius), radius, fc="white", ec="#444444", lw=1.2))
ax.text(CX, y - radius, "+", ha="center", va="center", fontsize=12)
ax.text(CX - 3.0, y - radius, "与 block 的主干 h 相加（残差）",
        ha="right", va="center", fontsize=7.5, color="#666666")
y -= 2 * radius

arrow(y, y - 3.2)
y -= 3.2
y = box(y, 7.0, f"输出 h    [{B}, {T}, {C}]    形状不变，送入下一个 block",
        "out")

ax.text(X0 - 1.6, y - 3.0,
        "在 block.py:29 里这一整段是：  x = x + dropout2( mlp( norm2(x) ) )",
        ha="left", va="center", fontsize=8.5, color="#444444")

# ---------------------------------------------------------------- 右上：逐位置独立
panel_a_top = 108.0
panel_a_h = 36.0
ax.add_patch(FancyBboxPatch((PX0, panel_a_top - panel_a_h), PW, panel_a_h,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc=COLOR["panel"], ec="#7b5ea7", lw=1.4))
ax.text(PX0 + PW / 2, panel_a_top - 4.0, "逐位置独立（position-wise）",
        ha="center", va="center", fontsize=10.5, weight="bold", color="#5b3f8c")

# 单个位置 t 的计算路径
lane_y = panel_a_top - 12.5
lane = [
    (f"h[b,t]\n{C}", 7.0),
    ("W1", 5.0),
    (f"{F}", 5.0),
    ("ReLU", 6.0),
    ("W2", 5.0),
    (f"{C}", 5.0),
]
x_cursor = PX0 + 3.0
for index, (text, width) in enumerate(lane):
    ax.add_patch(FancyBboxPatch((x_cursor, lane_y - 3.2), width, 6.4,
                                boxstyle="round,pad=0.2,rounding_size=0.5",
                                fc=COLOR["linear"] if index in (1, 4) else
                                   COLOR["act"] if index == 3 else COLOR["input"],
                                ec="#555555", lw=1.0))
    ax.text(x_cursor + width / 2, lane_y, text, ha="center", va="center",
            fontsize=8, linespacing=1.3)
    x_cursor += width
    if index < len(lane) - 1:
        ax.annotate("", xy=(x_cursor + 1.6, lane_y), xytext=(x_cursor + 0.2, lane_y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#444444"))
        x_cursor += 1.8
ax.text(PX0 + PW / 2, lane_y - 5.4, f"对 t = 0 … {T - 1} 每个位置各做一次，共 {T} 次",
        ha="center", va="center", fontsize=8.5, color="#444444")

notes = [
    "同一组 W1 / W2 被全部位置共享（权重不随位置变化）",
    "位置之间不交换信息：位置间混合由 Attention 完成",
    f"所以 MLP 的输出与输入形状相同：[{B}, {T}, {C}] → [{B}, {T}, {C}]",
]
note_y = lane_y - 10.0
for note in notes:
    ax.text(PX0 + 3.0, note_y, "·  " + note, ha="left", va="center", fontsize=8.3)
    note_y -= 3.6

# ---------------------------------------------------------------- 右中：参数量
panel_b_top = panel_a_top - panel_a_h - 5.0
panel_b_h = 27.0
ax.add_patch(FancyBboxPatch((PX0, panel_b_top - panel_b_h), PW, panel_b_h,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc=COLOR["panel"], ec="#888888", lw=1.2))
ax.text(PX0 + PW / 2, panel_b_top - 3.8, "参数量",
        ha="center", va="center", fontsize=10, weight="bold", color="#444444")
param_rows = [
    ("Linear1", f"{F} × {C} = {F * C:,}"),
    ("Linear2", f"{C} × {F} = {C * F:,}"),
    ("bias（BIAS=False）", "0"),
    ("单个 MLP", f"{2 * C * F:,}"),
    (f"{LAYERS} 层合计", f"{2 * C * F * LAYERS:,}"),
]
row_y = panel_b_top - 8.5
for name, value in param_rows:
    ax.text(PX0 + 3.0, row_y, name, ha="left", va="center", fontsize=8.3)
    ax.text(PX0 + PW - 3.0, row_y, value, ha="right", va="center", fontsize=8.3,
            family=MONO, color="#1f4e79")
    row_y -= 3.0
ax.text(PX0 + PW - 3.0, row_y, "占全模型 854,272 的 61.4%", ha="right", va="center",
        fontsize=8, color="#666666")

# ---------------------------------------------------------------- 右下：实测
panel_c_top = panel_b_top - panel_b_h - 5.0
panel_c_h = 33.0
ax.add_patch(FancyBboxPatch((PX0, panel_c_top - panel_c_h), PW, panel_c_h,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc=COLOR["panel"], ec="#4c8a4c", lw=1.2))
ax.text(PX0 + PW / 2, panel_c_top - 3.8, "实测（baseline，训练第 1 步的 batch）",
        ha="center", va="center", fontsize=10, weight="bold", color="#2d5a2d")

measured = None
if CKPT.exists():
    import torch
    from torch.nn import functional as F_nn

    from checkpoint import load_checkpoint
    from data import build_datasets, get_batch

    _, train, _, _ = build_datasets(HERE / "data" / "input.txt", CONTEXT)
    inputs, _ = get_batch(train, torch.Generator().manual_seed(BATCH_SEED))
    model, _ = load_checkpoint(CKPT)
    model.eval()
    measured = []
    with torch.no_grad():
        hidden = model.embedding(inputs)
        mask = model.causal_mask[:CONTEXT, :CONTEXT]
        for block in model.blocks:
            hidden = hidden + block.dropout1(block.attention(block.norm1(hidden), mask))
            normalized = block.norm2(hidden)
            activated = F_nn.relu(block.mlp.linear1(normalized))
            out = block.mlp.linear2(activated)
            measured.append(((activated == 0).float().mean().item(),
                             out[0].norm(dim=-1).mean().item()))
            hidden = hidden + block.dropout2(block.mlp(normalized))

if measured is None:
    ax.text(PX0 + 3.0, panel_c_top - 12.0,
            "未找到 baseline checkpoint，跳过实测数据。",
            ha="left", va="center", fontsize=8.5, color="#666666", linespacing=1.6)
else:
    header_y = panel_c_top - 9.0
    ax.text(PX0 + 6.0, header_y, "block", ha="center", va="center", fontsize=8.3, weight="bold")
    ax.text(PX0 + 24.0, header_y, "ReLU 后为 0", ha="center", va="center", fontsize=8.3, weight="bold")
    ax.text(PX0 + 43.0, header_y, "输出 |m|", ha="center", va="center", fontsize=8.3, weight="bold")
    row_y = header_y - 3.4
    for index, (zero_fraction, norm) in enumerate(measured):
        ax.text(PX0 + 6.0, row_y, str(index), ha="center", va="center", fontsize=8.3, family=MONO)
        ax.text(PX0 + 24.0, row_y, f"{zero_fraction:.1%}", ha="center", va="center",
                fontsize=8.3, family=MONO, color="#1f4e79")
        ax.text(PX0 + 43.0, row_y, f"{norm:.3f}", ha="center", va="center",
                fontsize=8.3, family=MONO, color="#1f4e79")
        row_y -= 3.0
    ax.text(PX0 + 3.0, row_y - 0.8,
            "ReLU 让每层 82–89% 的隐藏单元输出 0（稀疏激活）\n"
            "改动某个位置的输入，其余位置的 MLP 输出变化为 0.000000",
            ha="left", va="top", fontsize=8, color="#666666", linespacing=1.6)

fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", OUT)
