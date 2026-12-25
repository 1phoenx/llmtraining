"""因果遮罩检查：修改未来 token，比较更早位置的 logits。

五种设置（同一份权重、eval 模式、关闭 dropout）：
  A. 全部 4 个 block 都有因果遮罩（model.py 默认 causal=True）
  B. 全部 block 都没有遮罩（相当于 train.py --no-causal）
  C. 挑战题设置：第 1 个 block（block0）没有遮罩，后面 3 个 block 有因果遮罩
  D. 同 C，但取消 embedding 与 LM head 的权重共享，检验泄漏是否来自共享权重
  E. 全部因果，取消权重共享

用法：python month1/checks/causal_check.py [--ckpt 路径]
不给 --ckpt 时使用未训练模型（seed 42）。
需要本地数据 month1/code/data/input.txt（不随仓库上传）。
"""
import argparse
import copy
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"  # month1/code
sys.path.insert(0, str(CODE))

import torch
from config import CONTEXT, SEED, VOCAB_SIZE
from data import split_bytes
from model import LanguageModel

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=Path, default=None)
args = parser.parse_args()

torch.manual_seed(SEED)
if args.ckpt:
    from checkpoint import load_checkpoint
    model, tokenizer = load_checkpoint(args.ckpt)
    print(f"模型: 已训练 checkpoint {args.ckpt}")
else:
    model = LanguageModel(VOCAB_SIZE)
    print(f"模型: 未训练 (seed {SEED})，字节级 4 层配置")
model.eval()

data_path = CODE / "data" / "input.txt"
if not data_path.exists():
    raise SystemExit(f"缺少数据文件 {data_path}。该文件按 .gitignore 不上传，需本地准备 Tiny Shakespeare。")

raw = data_path.read_bytes()
_, val_bytes = split_bytes(raw)
val = torch.tensor(list(val_bytes), dtype=torch.long)
g = torch.Generator().manual_seed(2026)
start = torch.randint(len(val) - CONTEXT, (1,), generator=g).item()
probe = val[start:start + CONTEXT].unsqueeze(0)
POS = 40
changed = probe.clone()
changed[0, POS] = (changed[0, POS] + 1) % VOCAB_SIZE
print(f"输入: 验证集一段，形状 {tuple(probe.shape)}；修改位置 {POS} 的字节 {probe[0, POS].item()} -> {changed[0, POS].item()}")
print(f"比较: 位置 0..{POS-1} 的 logits（这些位置在因果模型里不应该看到位置 {POS}）")
print()


def forward_blocks(m, ids, causal_flags):
    """与 model.forward 相同，但每个 block 单独决定是否使用因果遮罩。"""
    length = ids.shape[1]
    hidden = m.embedding(ids)
    for block, use_causal in zip(m.blocks, causal_flags):
        mask = m.causal_mask[:length, :length] if use_causal else None
        hidden = block(hidden, mask)
    return m.head(m.norm(hidden))


def compare(label, m, flags):
    with torch.no_grad():
        before = forward_blocks(m, probe, flags)
        after = forward_blocks(m, changed, flags)
        # 同时记录每一层残差流在早期位置的变化，看未来信息从哪一层进入
        h0, h1 = m.embedding(probe), m.embedding(changed)
        layer_deltas = [("embedding", (h0[0, :POS] - h1[0, :POS]).abs().max().item())]
        for i, (block, use_causal) in enumerate(zip(m.blocks, flags)):
            mask = m.causal_mask[:CONTEXT, :CONTEXT] if use_causal else None
            h0, h1 = block(h0, mask), block(h1, mask)
            layer_deltas.append((f"block{i}{'(因果)' if use_causal else '(无遮罩)'}",
                                 (h0[0, :POS] - h1[0, :POS]).abs().max().item()))
    earlier = (before[0, :POS] - after[0, :POS]).abs().max().item()
    later = (before[0, POS:] - after[0, POS:]).abs().max().item()
    print(f"{label}")
    print(f"  各 block 遮罩: {['因果' if f else '无' for f in flags]}")
    print(f"  位置 {POS} 之前的 logits 最大变化: {earlier:.6g}")
    print(f"  位置 {POS} 及之后的 logits 最大变化: {later:.6g}")
    print(f"  早期位置是否受未来 token 影响: {earlier > 1e-5}")
    print("  早期位置残差流逐层最大变化: " + ", ".join(f"{n} {d:.6g}" for n, d in layer_deltas))
    print()
    return earlier


# 与 model(x) 一致性自检
with torch.no_grad():
    same = torch.equal(forward_blocks(model, probe, [True] * 4), model(probe))
print(f"自检: 自定义逐 block 前向（全因果）与 model(x) 完全一致: {same}")
print()

a = compare("A. 全部 block 有因果遮罩", model, [True, True, True, True])
b = compare("B. 全部 block 无遮罩 (--no-causal)", model, [False, False, False, False])
c = compare("C. 挑战题: block0 无遮罩, block1-3 有因果遮罩", model, [False, True, True, True])

# D: 取消权重共享（复制一份独立的 head 权重，数值不变）
untied = copy.deepcopy(model)
untied.head.weight = torch.nn.Parameter(untied.embedding.tokens.weight.detach().clone())
print(f"D 设置: head.weight 与 embedding 共享 = {untied.head.weight is untied.embedding.tokens.weight}；"
      f"数值与原权重相同 = {torch.equal(untied.head.weight, untied.embedding.tokens.weight)}")
d = compare("D. 挑战题设置 + 取消权重共享", untied, [False, True, True, True])

# E: 全部因果 + 取消权重共享
e = compare("E. 全部因果 + 取消权重共享", untied, [True, True, True, True])

print("小结:")
print(f"  A 全因果: 早期变化 {a:.6g} -> 没有泄漏")
print(f"  B 全无遮罩: 早期变化 {b:.6g} -> 泄漏")
print(f"  C 只有第一层无遮罩、后面都有因果遮罩: 早期变化 {c:.6g} -> {'仍然泄漏' if c > 1e-5 else '没有泄漏'}")
print(f"  D 同 C 但取消共享权重: 早期变化 {d:.6g} -> {'仍然泄漏，说明泄漏不依赖共享权重' if d > 1e-5 else '没有泄漏'}")
print(f"  E 全因果但取消共享权重: 早期变化 {e:.6g}")
