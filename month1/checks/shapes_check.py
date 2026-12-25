"""形状检查：从输入到 LM head，标出隐藏维度 C=128 与词表维度 V=256。

用法（仓库任意目录）：
  python month1/checks/shapes_check.py [--ckpt 路径]
不给 --ckpt 时使用未训练模型（seed 42）。
"""
import argparse
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"  # month1/code
sys.path.insert(0, str(CODE))

import torch
from config import BATCH, CONTEXT, SEED, VOCAB_SIZE, WIDTH
from model import LanguageModel

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=Path, default=None)
args = parser.parse_args()

torch.manual_seed(SEED)
if args.ckpt:
    from checkpoint import load_checkpoint
    model, _ = load_checkpoint(args.ckpt)
    print(f"模型: 已训练 checkpoint {args.ckpt}")
else:
    model = LanguageModel(VOCAB_SIZE)
    print(f"模型: 未训练 (seed {SEED})")
model.eval()

x = torch.randint(0, VOCAB_SIZE, (BATCH, CONTEXT))
y = torch.randint(0, VOCAB_SIZE, (BATCH, CONTEXT))

print(f"config: WIDTH(隐藏维 C) = {WIDTH}, VOCAB_SIZE(词表 V) = {VOCAB_SIZE}, CONTEXT(T) = {CONTEXT}, BATCH(B) = {BATCH}")
print()
print(f"{'阶段':<22}{'形状':<18}说明")

def row(name, t, note):
    print(f"{name:<22}{str(tuple(t.shape)):<18}{note}")

with torch.no_grad():
    row("输入 x (token id)", x, "(B, T)：每个位置是一个字节 id，0..255")
    h = model.embedding(x)
    row("embedding 输出", h, "(B, T, C)：最后一维是隐藏维 C=128")
    for i, block in enumerate(model.blocks):
        h = block(h, model.causal_mask[:CONTEXT, :CONTEXT])
        row(f"block{i} 输出", h, "(B, T, C)：block 不改变形状")
    hn = model.norm(h)
    row("final norm 输出", hn, "(B, T, C)：仍是隐藏维 128")
    logits = model.head(hn)
    row("LM head 输出 logits", logits, "(B, T, V)：最后一维是词表 V=256，每个位置对 256 个字节各打一个分")
    out = model(x)
    row("model(x)", out, "(B, T, V)")

print()
print(f"head.weight 形状 {tuple(model.head.weight.shape)} = (V, C) = (256, 128)：把 128 维隐藏向量映射到 256 个词表分数")
print(f"head.weight 与 embedding.tokens.weight 是同一张量: {model.head.weight is model.embedding.tokens.weight}")
print(f"embedding.tokens.weight 形状 {tuple(model.embedding.tokens.weight.shape)} = (V, C)")
print()
print("logits 展平后送入交叉熵:")
print(f"  logits.flatten(0,1) {tuple(logits.flatten(0,1).shape)} = (B*T, V)，y.flatten() {tuple(y.flatten().shape)}")
loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
print(f"  loss 是标量，形状 {tuple(loss.shape)}，值 {loss.item():.4f}；随机猜测参考 ln(V) = {torch.log(torch.tensor(float(VOCAB_SIZE))).item():.4f}")
print()
print("结论: 考核时说的最终输出 (32, 256, 128) 是 LM head 之前的隐藏状态形状；")
print("      最终输出 logits 是 (32, 256, 256)，最后一维 256 代表词表中 256 个字节各自的分数。")
