"""Model and training constants shared across the month1 modules.

Byte-level scaling configuration (SmallGPTConfig):
  vocab 256, seq_len 256, d_model 128, 4 layers, 4 heads, FFN 512,
  dropout 0.15, bias False, tied embeddings.
"""

# 1. 数据与词表维度
VOCAB_SIZE = 256          # 字节级词表：每个 token 是一个 UTF-8 字节
CONTEXT = 256             # 上下文最大长度 T (seq_len)

# 2. 模型骨架
WIDTH = 128               # d_model / 嵌入维度 C
LAYERS = 4                # Transformer block 层数
HEADS = 4                 # 注意力头数 (head_dim = 128 / 4 = 32)
HEAD_DIM = WIDTH // HEADS
FFN_WIDTH = 4 * WIDTH     # MLP 隐藏层维度 = 512
DROPOUT = 0.15            # 残差子层与注意力权重的 dropout
BIAS = False              # 线性层不使用偏置
TIE_WEIGHTS = True        # Embedding 与 LM Head 共享权重

# 3. 训练与优化器超参数
BATCH = 32
STEPS = 1350              # ~11 epochs (每步 32*256 = 8,192 tokens)
LR = 8e-4                 # 峰值学习率
MIN_LR = 8e-5             # 余弦退火终点
WARMUP_STEPS = 75         # 线性预热步数
WEIGHT_DECAY = 0.1
BETA1 = 0.9
BETA2 = 0.95
GRAD_CLIP = 1.0

# 4. 验证与固定种子
EVAL_INTERVAL = 50        # 每 50 步评估一次
EVAL_BATCHES = 13         # 训练集固定评估批数
SEED = 42
BATCH_SEED = 43
EVAL_SEED = 2026
TRAIN_RATIO = 0.9
