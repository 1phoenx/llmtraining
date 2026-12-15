"""Train a small character-level autoregressive Transformer."""
# 解析命令行参数。
import argparse
# 写入损失表格。
import csv
# 为数据生成指纹。
import hashlib
# 保存实验配置。
import json
# 记录运行环境。
import platform
# 用 Path 处理文件路径。
from pathlib import Path

# 加载绘图库。
import matplotlib
# 使用无窗口后端，直接保存图片。
matplotlib.use("Agg")
# 导入画图接口。
import matplotlib.pyplot as plt
# 导入张量和自动求导工具。
import torch
# 导入可训练的网络层。
from torch import nn
# 导入交叉熵等计算函数。
from torch.nn import functional as F

# 每段最多读 64 个字符。
CONTEXT = 64
# 用 64 个数表示每个位置。
WIDTH = 64
# 每步并行处理 16 段。
BATCH = 16
# 堆叠两层 Transformer。
LAYERS = 2
# 每层分 4 个头读取上下文。
HEADS = 4




# 定义预测下一个字符的模型。
class LanguageModel(nn.Module):
    # 词表大小决定输入和输出各有多少字符。
    def __init__(self, vocab_size, causal=True):
        # 先初始化 PyTorch 模块。
        super().__init__()
        # 默认使用因果掩码；关掉后，每个位置可以看见右边的字符。
        self.causal = causal
        # 按字符 ID 查一条可学习的向量。
        self.tokens = nn.Embedding(vocab_size, WIDTH)
        # 按位置查一条向量，区分同一个字出现在第几位。
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        # 登记所有层，使优化器能找到它们的参数。
        self.blocks = nn.ModuleList(
            # 每个块包含注意力和前馈网络。
            nn.TransformerEncoderLayer(
                # 前馈网络的中间宽度是模型宽度的四倍，关闭 dropout。
                WIDTH, HEADS, dim_feedforward=4 * WIDTH, dropout=0,
                # 批次维在最前，归一化在各子层之前。
                batch_first=True, norm_first=True,
            )
            # 创建两层，各有独立参数。
            for _ in range(LAYERS)
        )
        # 将最后一层的输出归一化。
        self.norm = nn.LayerNorm(WIDTH)
        # 把 64 维表示转换成每个候选字符的分数。
        self.head = nn.Linear(WIDTH, vocab_size)
        # 登记随模型移动的掩码。
        self.register_buffer(
            # 上三角为 True，挡住当前位置右边的字符。
            "causal_mask", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1),
            # 掩码可重建，所以无需写入检查点。
            persistent=False,
        )

    # 输入是 [批大小, 序列长度] 的字符 ID。
    def forward(self, ids):
        # 取得每段实际输入长度。
        length = ids.shape[1]
        # 字符向量加位置向量，得到 [批大小, 长度, 64]。
        hidden = self.tokens(ids) + self.positions(torch.arange(length, device=ids.device))
        # 依次通过两个 Transformer 块。
        for block in self.blocks:
            # 因果模式下按实际长度切掩码，让当前位置只能看自己和前文。
            # 关掉因果掩码时传入 None，注意力可以看见整段，包括右边。
            mask = self.causal_mask[:length, :length] if self.causal else None
            hidden = block(hidden, src_mask=mask)
        # 返回 [批大小, 长度, 词表大小] 的 logits。
        return self.head(self.norm(hidden))


# 从一维字符 ID 序列抽取一批练习题。
def get_batch(data, generator):
    # 随机选 16 个起点，为最后一个目标多留一个字符。
    starts = torch.randint(len(data) - CONTEXT, (BATCH,), generator=generator)
    # 给每个起点加上 0 至 63，得到 16 行 64 列的索引。
    indices = starts[:, None] + torch.arange(CONTEXT)
    # 取前 64 个字符作输入，右移一位作目标，例如 hell 和 ello。
    return data[indices], data[indices + 1]


# 计算这批预测平均错多少。
def batch_loss(model, data, generator):
    # 从指定数据段取输入和标准答案。
    inputs, targets = get_batch(data, generator)
    # 每个位置给所有候选字符打分。
    logits = model(inputs)
    # 把前两维摊成 1024 个位置，与对应字符 ID 计算交叉熵。
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


# 不记录梯度，减少评估开销。
@torch.no_grad()
# 分别测训练和验证损失。
def evaluate(model, train, val):
    # 切换到评估模式。
    model.eval()
    # 收集两组平均损失。
    losses = []
    # 先测训练数据，再测留出的验证数据。
    for data in (train, val):
        # 重置为相同种子，使各轮评估抽到同样的窗口。
        generator = torch.Generator().manual_seed(2026)
        # 每组抽 12 批求平均，item 将标量转成 Python 数值。
        losses.append(sum(batch_loss(model, data, generator).item() for _ in range(12)) / 12)
    # 恢复训练模式。
    model.train()
    # 依次返回训练与验证损失。
    return losses


# 生成时无需记录梯度。
@torch.no_grad()
# 从一段提示开始续写。
def generate(model, prompt, vocab):
    # 建立字符到 ID 的映射。
    encode = {char: index for index, char in enumerate(vocab)}
    # 把提示编码为一条序列，形状是 [1, 提示长度]。
    ids = torch.tensor([[encode[char] for char in prompt]])
    # 固定采样种子便于比较输出。
    generator = torch.Generator().manual_seed(2026)
    # 切换到评估模式。
    model.eval()
    # 重复 300 次，每轮新增一个字符。
    for _ in range(300):
        # 只看最近 64 个字符，取最后一个位置的分数。
        logits = model(ids[:, -CONTEXT:])[:, -1, :]
        # 分数转成概率，再按概率抽取一个字符 ID。
        token = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)
        # 把抽到的字符接回输入供下一轮使用。
        ids = torch.cat((ids, token), dim=1)
    # 把提示和生成的字符一起解码。
    return "".join(vocab[index] for index in ids[0].tolist())


# 串起从原始文本到实验产物的流程。
def main():
    # 用文件开头的文档字符串作为帮助说明。
    parser = argparse.ArgumentParser(description=__doc__)
    # 要求传入原始文本路径。
    parser.add_argument("--data", type=Path, required=True)
    # 要求传入新输出目录。
    parser.add_argument("--out", type=Path, required=True)
    # 参数默认更新 600 步。
    parser.add_argument("--steps", type=int, default=600)
    # 指定 AdamW 学习率。
    parser.add_argument("--lr", type=float, default=0.001)
    # 默认打开因果掩码。加上这个开关后，注意力可以看见未来字符。
    parser.add_argument("--no-causal", action="store_true")
    # 解析终端传入的参数。
    args = parser.parse_args()
    # 检查步数和学习率是否为正。
    if args.steps < 1 or args.lr <= 0:
        # 参数无效就退出并解释原因。
        parser.error("--steps and --lr must be positive")
    # 限制 CPU 运算使用的线程数。
    torch.set_num_threads(4)
    # 固定模型初始化种子。
    torch.manual_seed(42)
    # 读取原始字节以便核对数据指纹。
    raw = args.data.read_bytes()
    # 按 UTF-8 还原文本。
    text = raw.decode("utf-8")
    # 前 90% 用于训练，后 10% 留出验证。
    split = int(len(text) * 0.9)
    # 用训练部分建立排序后的字符词表。
    vocab = sorted(set(text[:split]))
    # 给每个字符分配唯一整数 ID。
    encode = {char: index for index, char in enumerate(vocab)}
    # 两段都至少需要 65 字符才能组成输入和目标。
    if min(split, len(text) - split) <= CONTEXT:
        # 数据太短就停止。
        parser.error("both splits must be longer than the context window")
    # 检查验证集有没有训练时没见过的字符。
    if not set(text[split:]).issubset(encode):
        # 当前词表没有未知字符 ID，因此报错。
        parser.error("validation split contains characters absent from training")
    # 编码训练段。
    train = torch.tensor([encode[char] for char in text[:split]])
    # 用相同词表编码验证段。
    val = torch.tensor([encode[char] for char in text[split:]])
    # 创建新目录，避免覆盖已有实验。
    args.out.mkdir(parents=True, exist_ok=False)

    # 用词表大小创建随机初始化的模型。
    model = LanguageModel(len(vocab), causal=not args.no_causal)
    # 用 AdamW 更新模型参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # 独立固定训练窗口的抽样顺序。
    generator = torch.Generator().manual_seed(43)
    # 收集复跑需要的设置。
    config = {
        # 保存学习率、步数和初始化种子。
        "learning_rate": args.lr, "steps": args.steps, "seed": 42,
        # 保存抽样种子和设备。
        "batch_seed": 43, "eval_seed": 2026, "device": "cpu",
        # 保存线程数和操作系统。
        "threads": torch.get_num_threads(), "platform": platform.platform(),
        # 保存 Python 与 PyTorch 版本。
        "python": platform.python_version(), "torch": str(torch.__version__),
        # 保存绘图库版本与优化器名称。
        "matplotlib": matplotlib.__version__, "optimizer": "AdamW",
        # 保存默认权重衰减和数据文件指纹。
        "weight_decay": 0.01, "data_sha256": hashlib.sha256(raw).hexdigest(),
        # 保存两个数据段各有多少字符。
        "train_tokens": len(train), "val_tokens": len(val),
        # 记录累计预测位置数，同一字符可被重复采样。
        "processed_train_tokens": args.steps * BATCH * CONTEXT,
        # 保存每批段数、每段长度和模型宽度。
        "batch_size": BATCH, "context": CONTEXT, "width": WIDTH,
        # 保存层数、头数和词表大小。
        "layers": LAYERS, "heads": HEADS, "vocab_size": len(vocab),
        # 统计模型所有参数张量的元素数。
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        # 记录这次是否使用因果掩码。
        "causal": not args.no_causal,
    }
    # 将配置写成易读的 JSON。
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    # 先测还没更新过的模型，作为第 0 步。
    rows = [(0, *evaluate(model, train, val))]
    # 打开 CSV，离开代码块后自动关闭。
    with (args.out / "loss.csv").open("w", newline="") as loss_file:
        # 创建写入器。
        writer = csv.writer(loss_file)
        # 写出列名。
        writer.writerow(["step", "train_loss", "val_loss"])
        # 记录第 0 步的两项损失。
        writer.writerow(rows[0])
        # 从第 1 步迭代到指定步数。
        for step in range(1, args.steps + 1):
            # 清空上一轮梯度，避免它们累加。
            optimizer.zero_grad(set_to_none=True)
            # 抽训练批次，算分数和损失。
            loss = batch_loss(model, train, generator)
            # 沿计算图反向求各参数的梯度。
            loss.backward()
            # 让 AdamW 根据梯度更新权重。
            optimizer.step()
            # 每 100 步评估一次，最后一步也评估。
            if step % 100 == 0 or step == args.steps:
                # 把步数和两项损失放到同一条记录。
                row = (step, *evaluate(model, train, val))
                # 保留记录以便画图。
                rows.append(row)
                # 同时写入 CSV。
                writer.writerow(row)
                # 立即把缓冲数据写出去。
                loss_file.flush()
                # 在终端显示训练进度。
                print(f"step {step:4}  train {row[1]:.4f}  val {row[2]:.4f}", flush=True)

    # 把评估记录按列拆开。
    steps, train_losses, val_losses = zip(*rows)
    # 绘制训练损失。
    plt.plot(steps, train_losses, label="Train")
    # 在同一张图上绘制验证损失。
    plt.plot(steps, val_losses, label="Validation")
    # 标明横轴是更新次数。
    plt.xlabel("Optimizer steps")
    # 标明纵轴是以自然对数计算的每字符平均交叉熵。
    plt.ylabel("Cross-entropy (nats per character)")
    # 显示两条曲线的图例。
    plt.legend()
    # 调整四周留白。
    plt.tight_layout()
    # 保存 PNG 图片。
    plt.savefig(args.out / "loss.png", dpi=150)
    # 用文本开头的 20 个字符引导续写。
    prompt = text[:20]
    # 将生成结果保存为 UTF-8 文本。
    (args.out / "sample.txt").write_text(generate(model, prompt, vocab) + "\n", encoding="utf-8")
    # 保存模型权重和字符词表。
    torch.save({"model": model.state_dict(), "vocab": vocab}, args.out / "model.pt")


# 直接运行本文件时才启动训练。
if __name__ == "__main__":
    # 执行完整训练流程。
    main()
