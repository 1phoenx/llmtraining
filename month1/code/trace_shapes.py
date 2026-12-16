"""沿代码追踪一个 batch 经过模型的形状变化，并打印关键数值。

    ../../.venv/bin/python trace_shapes.py
    ../../.venv/bin/python trace_shapes.py --ckpt ../experiment/baseline/model.pt

只读：不训练、不改任何文件。未给 --ckpt 时用固定种子现建一个未训练模型。
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from config import BATCH, BATCH_SEED, CONTEXT, SEED
from data import build_datasets, get_batch
from model import LanguageModel

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "input.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--ckpt", type=Path, default=None)
    args = parser.parse_args()

    tokenizer, train, _, _ = build_datasets(args.data, CONTEXT)
    inputs, targets = get_batch(train, torch.Generator().manual_seed(BATCH_SEED))
    print("输入 x", tuple(inputs.shape), "| 目标 y", tuple(targets.shape))

    if args.ckpt is None:
        torch.manual_seed(SEED)
        model = LanguageModel(len(tokenizer), causal=True)
        print("模型: 未训练 (seed %d)" % SEED)
    else:
        from checkpoint import load_checkpoint
        model, _ = load_checkpoint(args.ckpt)
        print("模型:", args.ckpt)
    model.eval()

    # ---- 用 forward hook 记录每个子模块的输入/输出形状 ----
    trace = []

    def hook(name):
        def record(_module, module_input, module_output):
            if torch.is_tensor(module_output):
                trace.append((name, tuple(module_input[0].shape), tuple(module_output.shape)))
        return record

    model.embedding.register_forward_hook(hook("embedding"))
    for index, block in enumerate(model.blocks):
        block.norm1.register_forward_hook(hook(f"block{index}.norm1"))
        block.attention.register_forward_hook(hook(f"block{index}.attention"))
        block.norm2.register_forward_hook(hook(f"block{index}.norm2"))
        block.mlp.register_forward_hook(hook(f"block{index}.mlp"))
        block.register_forward_hook(hook(f"block{index}.out"))
    model.norm.register_forward_hook(hook("final norm"))
    model.head.register_forward_hook(hook("head"))

    with torch.no_grad():
        logits = model(inputs)
    print("\n=== 形状追踪 ===")
    for name, shape_in, shape_out in trace:
        print(f"{name:16s} {str(shape_in):18s} -> {str(shape_out)}")
    print(f"{'model(x)':16s} {str(tuple(inputs.shape)):18s} -> {tuple(logits.shape)}")

    # ---- 参数量 ----
    print("\n=== 参数量 ===")
    for name, module in model.named_children():
        print(f"{name:10s} {sum(p.numel() for p in module.parameters()):>9,}")
    print(f"{'单个 block':10s} {sum(p.numel() for p in model.blocks[0].parameters()):>9,}")
    print(f"{'合计':10s} {sum(p.numel() for p in model.parameters()):>9,}")
    print("head.weight 与 embedding.tokens.weight 共享:",
          model.head.weight is model.embedding.tokens.weight)

    # ---- Attention 内部 ----
    attention = model.blocks[0].attention
    batch, length, width = model.embedding(inputs).shape
    print("\n=== Attention 内部 (block0) ===")
    print("in_proj_weight", tuple(attention.in_proj_weight.shape),
          "| heads", attention.heads, "| head_dim", attention.head_dim)
    with torch.no_grad():
        hidden = model.embedding(inputs)
        qkv = F.linear(hidden, attention.in_proj_weight, attention.in_proj_bias)
        q, k, v = qkv.split(width, dim=-1)
        print("qkv", tuple(qkv.shape), "| q/k/v 各", tuple(q.shape))
        q = q.view(batch, length, attention.heads, attention.head_dim).transpose(1, 2)
        k = k.view(batch, length, attention.heads, attention.head_dim).transpose(1, 2)
        print("拆头后 q/k/v", tuple(q.shape), "(batch, heads, length, head_dim)")
        scores = (q @ k.transpose(-2, -1)) / (attention.head_dim ** 0.5)
        print("scores", tuple(scores.shape))
        mask = model.causal_mask[:length, :length]
        print("mask", tuple(mask.shape), mask.dtype, "| 被屏蔽的格子:", int(mask.sum()),
              "= T(T-1)/2 =", length * (length - 1) // 2)
        weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        print("weights", tuple(weights.shape), "| 位置 0 看向未来的权重和:",
              float(weights[0, 0, 0, 1:].sum()))

    # ---- Pre-Norm + 残差 ----
    print("\n=== 残差流范数 (batch 行 0 平均, eval 模式) ===")
    with torch.no_grad():
        hidden = model.embedding(inputs)
        print(f"  embedding  {hidden[0].norm(dim=-1).mean():.3f}")
        for index, block in enumerate(model.blocks):
            branch_attention = block.dropout1(block.attention(block.norm1(hidden), mask))
            hidden = hidden + branch_attention
            branch_mlp = block.dropout2(block.mlp(block.norm2(hidden)))
            hidden = hidden + branch_mlp
            print(f"  block {index}    {hidden[0].norm(dim=-1).mean():.3f}"
                  f"   (注意力分支 {branch_attention[0].norm(dim=-1).mean():.3f},"
                  f" MLP 分支 {branch_mlp[0].norm(dim=-1).mean():.3f})")

    # ---- Loss ----
    print("\n=== 输出与 Loss ===")
    with torch.no_grad():
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        per_position = F.cross_entropy(logits[0], targets[0], reduction="none")
    print("logits.flatten(0,1)", tuple(logits.flatten(0, 1).shape),
          "| y.flatten()", tuple(targets.flatten().shape))
    print("mean loss:", round(loss.item(), 4), "| 行 0 逐位置均值:", round(per_position.mean().item(), 4))
    print("参考: ln(vocab) =", round(float(torch.tensor(float(len(tokenizer))).log()), 4))


if __name__ == "__main__":
    main()
