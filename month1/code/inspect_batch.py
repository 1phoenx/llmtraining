"""检查一条真实的训练输入/目标：形状、右移对齐、编号范围、训练/验证隔离。

直接运行（在任意目录下都可以，路径按脚本自身位置解析）：

    ../../.venv/bin/python inspect_batch.py

可选参数：

    --data     数据文件，默认 data/input.txt
    --start    指定第 0 行的起点下标；不给则用训练第 1 步真实抽到的起点
    --position 单独展开窗口内某个位置：它看到的输入、对应的目标；
               配合 --ckpt 时还会打印模型在该位置的 top-5 预测
    --ckpt     模型 checkpoint，例如 ../experiment/baseline/model.pt
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from config import BATCH, BATCH_SEED, CONTEXT
from data import build_datasets, get_batch

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "input.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--position", type=int, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    args = parser.parse_args()

    tokenizer, train, val, data_sha256 = build_datasets(args.data, CONTEXT)

    print("数据文件:", args.data)
    print("sha256:", data_sha256)

    # ---- 训练第 1 步真实抽到的那一批 ----
    generator = torch.Generator().manual_seed(BATCH_SEED)
    inputs, targets = get_batch(train, generator)
    print("\nshapes", tuple(inputs.shape), tuple(targets.shape))
    print("右移一位:", torch.equal(inputs[:, 1:], targets[:, :-1]))
    print("batch 里 id 最小/最大:", int(inputs.min()), int(inputs.max()))
    print("batch 里不同 id 的个数:", len(set(inputs.flatten().tolist())))

    # ---- 训练 / 验证隔离 ----
    raw = args.data.read_bytes()
    print("\n训练集/验证集字节数:", len(train), len(val))
    print("原文字节数:", len(raw))
    print("拼接等于原文:", bytes(train.tolist() + val.tolist()) == raw)
    print("切分点下标:", len(train))

    # ---- 第 0 行窗口在训练集中的位置 ----
    if args.start is None:
        starts = torch.randint(len(train) - CONTEXT, (BATCH,),
                               generator=torch.Generator().manual_seed(BATCH_SEED))
        start = int(starts[0])
        label = "训练第 1 步真实抽到的第 0 行"
    else:
        start = args.start
        label = "手动指定的第 0 行"
        if not 0 <= start <= len(train) - CONTEXT - 1:
            parser.error(f"--start 必须在 0..{len(train) - CONTEXT - 1} 之间")

    print(f"\n{label} 起点:", start)
    print("输入下标:", start, "..", start + CONTEXT - 1)
    print("目标下标:", start + 1, "..", start + CONTEXT)
    print("训练集最后一个可用起点:", len(train) - CONTEXT - 1)
    print("窗口不越过切分点:", start + CONTEXT <= len(train) - 1)

    # ---- 前 20 个位置：输入字节 -> 目标字节 ----
    row_inputs = train[start:start + CONTEXT].tolist()
    row_targets = train[start + 1:start + CONTEXT + 1].tolist()
    print("\npos | 输入 id 输入字符 | 目标 id 目标字符")
    for position in range(20):
        source = row_inputs[position]
        target = row_targets[position]
        print(f"{position:3d} | {source:6d} {chr(source)!r:8} | {target:6d} {chr(target)!r:8}")

    # ---- 窗口原文 ----
    print("\n窗口原文（输入）:")
    print(repr(tokenizer.decode(row_inputs)))

    # ---- 单独展开一个位置 ----
    if args.position is not None:
        position = args.position
        if not 0 <= position < CONTEXT:
            parser.error(f"--position 必须在 0..{CONTEXT - 1} 之间")

        print(f"\n=== 位置 {position} ===")
        print(f"模型看到的输入 x[0..{position}] = {tokenizer.decode(row_inputs[:position + 1])!r}")
        print(f"对应的目标 y[{position}] = id {row_targets[position]} {chr(row_targets[position])!r}"
              f"  （训练集下标 {start + position + 1}）")
        print(f"下一个输入 x[{position + 1}] = id {row_inputs[position + 1]}"
              f" {chr(row_inputs[position + 1])!r}  <- 和目标是同一个字节"
              if position + 1 < CONTEXT else "这是窗口最后一个位置，目标来自窗口外的下一个字节")

        if args.ckpt is not None:
            from checkpoint import load_checkpoint

            model, _ = load_checkpoint(args.ckpt)
            model.eval()
            inputs = train[start:start + CONTEXT][None]
            with torch.no_grad():
                logits = model(inputs)
                probabilities = logits[0, position].softmax(dim=-1)
                top = probabilities.topk(5)
                position_loss = F.cross_entropy(logits[0, position:position + 1],
                                                train[start + position + 1][None]).item()

                if position + 1 < CONTEXT:
                    # 把下一个字节改掉，看这个位置的 logits 会不会变
                    changed = inputs.clone()
                    changed[0, position + 1] = ord("Z")
                    logits_changed = model(changed)
                    delta_up_to = (logits[0, :position + 1] - logits_changed[0, :position + 1]).abs().max().item()
                    delta_next = (logits[0, position + 1] - logits_changed[0, position + 1]).abs().max().item()
            print(f"\n模型在位置 {position} 的 top-5 预测（目标 {chr(row_targets[position])!r}）:")
            for probability, token_id in zip(top.values.tolist(), top.indices.tolist()):
                print(f"   {chr(token_id)!r:6} id={token_id:3d}  p={probability:.4f}")
            print(f"该位置 loss: {position_loss:.4f}")
            if position + 1 < CONTEXT:
                print(f"\n把 x[{position + 1}] 改成 'Z' 之后:")
                print(f"   logits[0..{position}] 最大变化 = {delta_up_to:.6f}")
                print(f"   logits[{position + 1}] 最大变化 = {delta_next:.4f}")
            else:
                print("\n窗口最后一个位置：目标字节不在输入窗口里，模型不可能提前看到它。")


if __name__ == "__main__":
    main()
