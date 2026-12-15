"""Generation: autoregressively sample the next character from the model.

Can be used as a library (``generate``) or as a script:

    python month1/generate.py --data month1/data/input.txt --ckpt month1/runs/new/model.pt \
        --prompt "First Citizen:" --out month1/sample.txt
"""

import argparse
from pathlib import Path

import torch

from checkpoint import load_checkpoint
from config import CONTEXT


@torch.no_grad()
def generate(model, prompt, tokenizer, num_tokens=300, seed=2026, context=CONTEXT):
    """Starting from ``prompt``, sample ``num_tokens`` characters one at a time."""
    ids = torch.tensor([tokenizer.encode(prompt)])
    generator = torch.Generator().manual_seed(seed)
    was_training = model.training
    model.eval()
    for _ in range(num_tokens):
        # 只看最近 context 个字符，取最后一个位置的分数。
        logits = model(ids[:, -context:])[:, -1, :]
        # 分数转成概率，再按概率抽取一个字符 ID。
        token = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)
        # 把抽到的字符接回输入供下一轮使用。
        ids = torch.cat((ids, token), dim=1)
    model.train(was_training)
    return tokenizer.decode(ids[0].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--causal", choices=("yes", "no"), default="yes")
    parser.add_argument("--prompt", type=str, default=None,
                        help="prompt text (default: first 20 characters of the data)")
    parser.add_argument("--num-tokens", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    model, tokenizer = load_checkpoint(args.ckpt, causal=args.causal == "yes")
    if args.prompt is None:
        args.prompt = args.data.read_text(encoding="utf-8")[:20]

    sample = generate(model, args.prompt, tokenizer, args.num_tokens, args.seed)
    if args.out is not None:
        args.out.write_text(sample + "\n", encoding="utf-8")
    print(sample)


if __name__ == "__main__":
    main()
