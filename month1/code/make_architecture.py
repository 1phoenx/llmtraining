"""画出 month1 字节级 Transformer 的架构图（含 tensor shape 与 dropout 位置）。

    ../../.venv/bin/python make_architecture.py

输出 architecture.png（与本脚本同目录）。只读代码里的常量，不加载数据或模型。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from config import (
    BATCH,
    CONTEXT,
    DROPOUT,
    FFN_WIDTH,
    HEADS,
    LAYERS,
    VOCAB_SIZE,
    WIDTH,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "architecture.png"

plt.rcParams["font.sans-serif"] = ["Heiti TC", "Arial Unicode MS", "Hiragino Sans GB", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False

B, T, C, V = BATCH, CONTEXT, WIDTH, VOCAB_SIZE
H = HEADS
D = C // H
F = FFN_WIDTH

COLOR = {
    "input": "#eeeeee",
    "embed": "#cfe3f7",
    "attn": "#d9efd3",
    "mlp": "#e4d9f2",
    "norm": "#f2f2f2",
    "drop": "#ffd9a8",
    "head": "#fff3bf",
    "loss": "#f8d7da",
    "panel": "#fbfbfb",
}
EDGE_DROP = "#d9730d"
MONO = "DejaVu Sans Mono"

X0, W = 10, 58          # 主流程列
PX0, PW = 78, 58        # 右侧面板列
CX = X0 + W / 2

fig, ax = plt.subplots(figsize=(14, 21.5))
ax.set_xlim(0, 142)
ax.set_ylim(-14, 204)
ax.set_aspect("equal")
ax.axis("off")


def box(top, height, text, kind, x=X0, width=W, fontsize=9, weight="normal",
        edge="#555555"):
    """画一个方块，top 是顶边 y，返回底边 y。"""
    ax.add_patch(FancyBboxPatch(
        (x, top - height), width, height,
        boxstyle="round,pad=0.35,rounding_size=0.8",
        fc=COLOR[kind], ec=edge, lw=1.2))
    ax.text(x + width / 2, top - height / 2, text, ha="center", va="center",
            fontsize=fontsize, weight=weight, linespacing=1.55)
    return top - height


def arrow(y_from, y_to, label=None, x=CX):
    ax.annotate("", xy=(x, y_to), xytext=(x, y_from),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#444444"))
    if label:
        ax.text(x + 1.6, (y_from + y_to) / 2, label, ha="left", va="center",
                fontsize=8, color="#1f4e79", family=MONO)


def plus(y_top, note):
    """残差相加的圆圈，y_top 是顶边，返回底边 y。"""
    radius = 1.5
    ax.add_patch(Circle((CX, y_top - radius), radius, fc="white", ec="#444444", lw=1.2))
    ax.text(CX, y_top - radius, "+", ha="center", va="center", fontsize=11)
    ax.text(CX - 3.0, y_top - radius, note, ha="right", va="center",
            fontsize=7.5, color="#666666")
    return y_top - 2 * radius


def drop_tag(top, height, tag):
    ax.text(X0 + W - 1.2, top - height / 2, tag, ha="right", va="center",
            fontsize=7.5, color=EDGE_DROP, weight="bold")


# ---------------------------------------------------------------- 标题
ax.text(71, 200, "字节级因果 Transformer（month1 / LanguageModel）",
        ha="center", va="center", fontsize=14, weight="bold")
ax.text(71, 195.5,
        f"B={B}  T={T}  C={C}  H={H}  D={D}  F={F}  V={V}    "
        f"{LAYERS} 层 Pre-Norm 残差块 · 无 bias · Embedding 与 LM Head 共享权重",
        ha="center", va="center", fontsize=9.5, color="#444444")

# ---------------------------------------------------------------- 主流程
y = 188.0
y = box(y, 5.2, f"输入 ids  x  [{B}, {T}]   (int64，每元素是一个字节 0..255)", "input")
arrow(y, y - 3.2, f"x  [{B}, {T}]")
y -= 3.2

y = box(y, 6.5,
        f"Token Embedding   nn.Embedding({V}, {C})\n每个字节 id 查一行 {C} 维向量",
        "embed")
arrow(y, y - 3.2, f"[{B}, {T}, {C}]")
y -= 3.2

y = box(y, 8.5,
        f"Position Embedding   nn.Embedding({T}, {C})   可学习的绝对位置编码\n"
        f"位置 = 窗口内下标 0..{T - 1}（不是文件偏移）；与 token 向量相加，不是拼接\n"
        f"随训练更新；没有正弦编码 / RoPE / 相对位置",
        "embed", fontsize=8.5, edge="#1f6fb2")
arrow(y, y - 2.6)
y = plus(y, "token + position")
arrow(y, y - 2.6, f"[{B}, {T}, {C}]")
y -= 2.6

y = box(y, 6.0, f"Dropout  p={DROPOUT}   (embedding 之后)", "drop", edge=EDGE_DROP)
drop_tag(y + 6.0, 6.0, "D1  ×1")
arrow(y, y - 3.0)
y -= 3.0

# ---- TransformerBlock × LAYERS
block_top = y
y -= 5.5                                  # 容器顶部留白，放标题

y = box(y, 6.0, f"LayerNorm  (norm1)   逐位置归一化 {C} 维", "norm")
arrow(y, y - 2.6)
y -= 2.6
attn_top = y
y = box(y, 9.0,
        f"Causal Multi-Head Self-Attention\n"
        f"{H} 个头，每头 {D} 维；内部形状见右侧面板",
        "attn", weight="bold")
attn_bottom = y
arrow(y, y - 2.6, f"[{B}, {T}, {C}]")
y -= 2.6
y = box(y, 6.0, f"Dropout  p={DROPOUT}   (注意力残差分支)", "drop", edge=EDGE_DROP)
drop_tag(y + 6.0, 6.0, f"D3  ×{LAYERS}")
arrow(y, y - 2.6)
y = plus(y, "残差：x = x + Dropout(Attention(LN(x)))")
arrow(y, y - 3.0, f"[{B}, {T}, {C}]")
y -= 3.0

y = box(y, 6.0, f"LayerNorm  (norm2)   逐位置归一化 {C} 维", "norm")
arrow(y, y - 2.6)
y -= 2.6
y = box(y, 15.0,
        f"MLP（逐位置独立，权重共享）\n"
        f"Linear {C}→{F}   →   ReLU   →   Linear {F}→{C}\n"
        f"[{B}, {T}, {C}] → [{B}, {T}, {F}] → [{B}, {T}, {C}]",
        "mlp")
arrow(y, y - 2.6)
y -= 2.6
y = box(y, 6.0, f"Dropout  p={DROPOUT}   (MLP 内部，linear2 之后)", "drop", edge=EDGE_DROP)
drop_tag(y + 6.0, 6.0, f"D4  ×{LAYERS}")
arrow(y, y - 2.6)
y -= 2.6
y = box(y, 6.0, f"Dropout  p={DROPOUT}   (MLP 残差分支)", "drop", edge=EDGE_DROP)
drop_tag(y + 6.0, 6.0, f"D5  ×{LAYERS}")
arrow(y, y - 2.6)
y = plus(y, "残差：x = x + Dropout(MLP(LN(x)))")
arrow(y, y - 4.6, f"[{B}, {T}, {C}]")
y -= 4.6

block_bottom = y
ax.add_patch(FancyBboxPatch((X0 - 3.5, block_bottom - 1.2), W + 7, block_top - block_bottom + 1.2,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc="none", ec="#888888", lw=1.4, linestyle="--"))
ax.text(X0 - 1.5, block_top - 2.6,
        f"TransformerBlock  × {LAYERS}     Pre-Norm：LayerNorm 在分支内部，残差主干不归一化",
        ha="left", va="center", fontsize=9.5, weight="bold", color="#444444")

# ---- 出块之后
y = box(y, 6.0, f"LayerNorm  (最终，head 之前)   {C} 维", "norm")
arrow(y, y - 3.0, f"[{B}, {T}, {C}]")
y -= 3.0
y = box(y, 8.5,
        f"LM Head   Linear {C}→{V}，无 bias\n"
        f"权重与 Token Embedding 共享同一张量  (TIE_WEIGHTS=True)",
        "head")
arrow(y, y - 3.0, f"logits  [{B}, {T}, {V}]")
y -= 3.0
y = box(y, 8.5,
        f"Cross-Entropy   logits.flatten(0,1) [{B * T}, {V}]  对  y.flatten() [{B * T}]\n"
        f"损失 = 标量（nats / byte）；位置 b,i 的预测对应的是下一个字节 y[b, i]",
        "loss")

# ---------------------------------------------------------------- 右侧：Attention 内部
panel_h = 61.0
panel_top = attn_top + 2.0
panel_bottom = panel_top - panel_h
ax.add_patch(FancyBboxPatch((PX0, panel_bottom), PW, panel_h,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc=COLOR["panel"], ec="#4c8a4c", lw=1.4))
ax.text(PX0 + PW / 2, panel_top - 4.0, "Attention 内部形状（每层相同）",
        ha="center", va="center", fontsize=10.5, weight="bold", color="#2d5a2d")

steps = [
    (f"x   [{B}, {T}, {C}]", "norm1 的输出"),
    (f"in_proj_weight [{3 * C}, {C}]  →  qkv [{B}, {T}, {3 * C}]", "一次 linear 同时算出 Q / K / V"),
    (f"split  →  q, k, v   [{B}, {T}, {C}]", f"沿最后一维按 {C} 切开"),
    (f"view + transpose  →  [{B}, {H}, {T}, {D}]", f"{C} 维切成 {H} 个头 × {D} 维"),
    (f"scores = q @ kᵀ / √{D}   [{B}, {H}, {T}, {T}]", f"每个头一张 {T}×{T} 的表"),
    ("masked_fill(causal_mask, -inf)", "上三角屏蔽，被屏蔽的格子数 = T(T-1)/2"),
    (f"softmax(dim=-1)   [{B}, {H}, {T}, {T}]", "位置 i 只能看到 0..i"),
    (f"Dropout  p={DROPOUT}   D2", "作用于 softmax 之后的注意力权重"),
    (f"weights @ v   [{B}, {H}, {T}, {D}]", "位置之间混合信息"),
    (f"transpose + view  →  [{B}, {T}, {C}]", f"{H} 个头拼回 {C} 维"),
    (f"out_proj [{C}, {C}]  →  [{B}, {T}, {C}]", f"混合 {H} 个头的信息"),
]
row_y = panel_top - 10.0
for index, (line, note) in enumerate(steps):
    is_dropout = line.startswith("Dropout")
    ax.text(PX0 + 3.0, row_y, line, ha="left", va="center", fontsize=8.3,
            family=MONO, color=EDGE_DROP if is_dropout else "#222222",
            weight="bold" if is_dropout else "normal")
    ax.text(PX0 + 3.0, row_y - 2.2, note, ha="left", va="center",
            fontsize=7.5, color="#777777")
    if index < len(steps) - 1:
        ax.annotate("", xy=(PX0 + 1.4, row_y - 3.3), xytext=(PX0 + 1.4, row_y - 1.5),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#4c8a4c"))
    row_y -= 4.4

ax.add_patch(FancyArrowPatch((X0 + W + 0.8, attn_top - 1.0), (PX0 - 0.8, panel_top - 1.0),
                             connectionstyle="arc3,rad=-0.12", linestyle=":",
                             lw=1.1, color="#4c8a4c"))
ax.add_patch(FancyArrowPatch((X0 + W + 0.8, attn_bottom + 1.0), (PX0 - 0.8, panel_bottom + 1.0),
                             connectionstyle="arc3,rad=0.12", linestyle=":",
                             lw=1.1, color="#4c8a4c"))

# ---------------------------------------------------------------- 右侧：Dropout 汇总
legend_h = 38.0
legend_top = panel_bottom - 6.0
legend_bottom = legend_top - legend_h
ax.add_patch(FancyBboxPatch((PX0, legend_bottom), PW, legend_h,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc=COLOR["panel"], ec=EDGE_DROP, lw=1.4))
ax.text(PX0 + PW / 2, legend_top - 4.0,
        f"Dropout 位置汇总（p={DROPOUT}，一次前向共 {1 + 4 * LAYERS} 处）",
        ha="center", va="center", fontsize=10.5, weight="bold", color=EDGE_DROP)

drop_rows = [
    ("D1", "Embedding 之后（token + position）", "×1"),
    ("D2", "Attention 内部，对 softmax 后的注意力权重", f"×{LAYERS}"),
    ("D3", "Attention 残差分支相加之前", f"×{LAYERS}"),
    ("D4", "MLP 内部，linear2 之后", f"×{LAYERS}"),
    ("D5", "MLP 残差分支相加之前", f"×{LAYERS}"),
]
row_y = legend_top - 10.0
for tag, where, count in drop_rows:
    ax.text(PX0 + 3.0, row_y, tag, ha="left", va="center", fontsize=8.5,
            color=EDGE_DROP, weight="bold")
    ax.text(PX0 + 8.0, row_y, where, ha="left", va="center", fontsize=8.5)
    ax.text(PX0 + PW - 3.0, row_y, count, ha="right", va="center", fontsize=8.5,
            family=MONO, color="#555555")
    row_y -= 3.8

ax.text(PX0 + 3.0, row_y - 1.0,
        "MLP 分支上 D4 与 D5 串联：保留概率 0.85 × 0.85 = 0.7225\n"
        "LayerNorm 之后、head 之前、loss 之前没有 dropout\n"
        "model.train() 时随机丢弃；model.eval()（验证 / 生成）时全部关闭",
        ha="left", va="top", fontsize=8, color="#666666", linespacing=1.6)

# ---------------------------------------------------------------- 右侧：参数量
param_h = 35.0
param_top = legend_bottom - 6.0
param_bottom = param_top - param_h
ax.add_patch(FancyBboxPatch((PX0, param_bottom), PW, param_h,
                            boxstyle="round,pad=0.6,rounding_size=1.2",
                            fc=COLOR["panel"], ec="#888888", lw=1.2))
ax.text(PX0 + PW / 2, param_top - 3.8, "参数量（合计 854,272）",
        ha="center", va="center", fontsize=10, weight="bold", color="#444444")
param_rows = [
    ("Token Embedding", f"{V}×{C} = {V * C:,}"),
    ("Position Embedding", f"{T}×{C} = {T * C:,}"),
    (f"Attention ×{LAYERS}", f"{C * 3 * C + C * C:,} × {LAYERS} = {(C * 3 * C + C * C) * LAYERS:,}"),
    (f"MLP ×{LAYERS}", f"{2 * C * F:,} × {LAYERS} = {2 * C * F * LAYERS:,}"),
    (f"LayerNorm ×{2 * LAYERS + 1}", f"2×{C} × {2 * LAYERS + 1} = {2 * C * (2 * LAYERS + 1):,}"),
    ("LM Head", "0"),
]
row_y = param_top - 9.0
for name, value in param_rows:
    ax.text(PX0 + 3.0, row_y, name, ha="left", va="center", fontsize=8.3)
    ax.text(PX0 + PW - 3.0, row_y, value, ha="right", va="center", fontsize=8.3,
            family=MONO, color="#1f4e79")
    row_y -= 3.2

ax.text(PX0 + 3.0, row_y - 0.6,
        "LM Head 的 32,768 与 Token Embedding 是同一张量，不重复计入\n"
        "weight decay 0.1 作用于全部参数（含 LayerNorm 与 Embedding）",
        ha="left", va="top", fontsize=7.8, color="#666666", linespacing=1.6)

fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("saved", OUT)
