"""梯度观察：对一个参数，打印 zero_grad / backward / 裁剪 / optimizer.step 前后的 .grad 与参数值。

训练步顺序与 month1/code/train.py 相同：
  zero_grad(optimizer) -> loss = batch_loss(...) -> backward(loss) -> clip_gradients(model, 1.0) -> update_parameters(optimizer)
zero_grad 内部是 optimizer.zero_grad(set_to_none=True)。

另外演示：
  - 不清零、连续两次 backward：梯度会累加
  - torch.no_grad() 关闭梯度记录：前向不建计算图，无法 backward；与 zero_grad、裁剪不是一回事
  - 验证 validate.py 与生成 generate.py 用 @torch.no_grad()，不会更新参数

用法：python month1/checks/gradient_observe.py
使用未训练模型（seed 42）和真实训练数据 month1/code/data/input.txt。
"""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"  # month1/code
sys.path.insert(0, str(CODE))

import torch
from backward import backward, clip_gradients, zero_grad
from config import BATCH_SEED, GRAD_CLIP, LR, SEED, VOCAB_SIZE, WEIGHT_DECAY
from data import build_datasets
from data import get_batch
from loss import batch_loss, cross_entropy
from model import LanguageModel
from optimizer import build_optimizer, update_parameters

data_path = CODE / "data" / "input.txt"
if not data_path.exists():
    raise SystemExit(f"缺少数据文件 {data_path}。该文件按 .gitignore 不上传，需本地准备 Tiny Shakespeare。")

torch.set_num_threads(4)
torch.manual_seed(SEED)
_, train, val, _ = build_datasets(data_path)
model = LanguageModel(VOCAB_SIZE)
optimizer = build_optimizer(model, LR, WEIGHT_DECAY)
generator = torch.Generator().manual_seed(BATCH_SEED)
model.train()

NAME = "blocks.0.attention.in_proj_weight"
param = dict(model.named_parameters())[NAME]
print(f"模型: 未训练 (seed {SEED})；观察参数: {NAME}，形状 {tuple(param.shape)}")
print(f"优化器 AdamW，本脚本未套用 warmup，lr 保持初始值 {optimizer.param_groups[0]['lr']}（峰值 LR={LR}），裁剪阈值 {GRAD_CLIP}")
print()


def snapshot(moment):
    g = param.grad
    g_none = g is None
    g_norm = "—" if g_none else f"{g.norm().item():.6f}"
    sq = 0.0
    any_grad = False
    for p in model.parameters():
        if p.grad is not None:
            any_grad = True
            sq += p.grad.detach().norm().item() ** 2
    global_norm = f"{sq ** 0.5:.6f}" if any_grad else "—（所有参数 .grad 都是 None）"
    print(f"[{moment}]")
    print(f"  {NAME}.grad is None: {g_none} | 该参数梯度范数: {g_norm} | 全局梯度范数: {global_norm}")
    print(f"  该参数值: 范数 {param.detach().norm().item():.6f} | 第 0 个元素 {param.detach().flatten()[0].item():.8f}")
    print()


def param_changed(before):
    return not torch.equal(before, param.detach())


print("========== 第 1 步（模型刚初始化，还没有梯度） ==========")
snapshot("开始前")
zero_grad(optimizer)
snapshot("zero_grad 之后")
loss = batch_loss(model, train, generator)
print(f"前向 loss = {loss.item():.4f} | loss.requires_grad = {loss.requires_grad} | loss.grad_fn = {type(loss.grad_fn).__name__}")
p_before_backward = param.detach().clone()
backward(loss)
snapshot("backward 之后")
print(f"  backward 是否改变了参数: {param_changed(p_before_backward)}")
print()
norm_before_clip = clip_gradients(model, GRAD_CLIP)
snapshot(f"裁剪之后（clip_grad_norm_ 返回裁剪前的全局范数 {norm_before_clip:.6f}）")
print(f"  裁剪是否改变了参数: {param_changed(p_before_backward)}")
print()
p_before_step = param.detach().clone()
g_before_step = param.grad.detach().clone()
update_parameters(optimizer)
snapshot("optimizer.step 之后")
print(f"  step 是否改变了参数: {param_changed(p_before_step)} | step 是否改变了 .grad: {not torch.equal(g_before_step, param.grad)}")
print()

print("========== 第 2 步（上一步留下的梯度还在） ==========")
snapshot("zero_grad 之前（= 上一步 step 之后）")
zero_grad(optimizer)
snapshot("zero_grad 之后（set_to_none=True，所以 .grad 变成 None，而不是填 0）")
loss = batch_loss(model, train, generator)
print(f"前向 loss = {loss.item():.4f}")
backward(loss)
snapshot("backward 之后")
norm_before_clip = clip_gradients(model, GRAD_CLIP)
snapshot(f"裁剪之后（裁剪前全局范数 {norm_before_clip:.6f}）")
update_parameters(optimizer)
snapshot("optimizer.step 之后")

print("========== 对照 1：如果忘记 zero_grad，梯度会累加（同一个 batch 连做两次 backward） ==========")
model.eval()  # 关闭 dropout，使同一 batch 的两次前向完全相同
print("（此对照切到 eval 模式关闭 dropout，否则两次前向的随机 dropout 不同，梯度不会正好翻倍）")
inputs, targets = get_batch(train, generator)
zero_grad(optimizer)
backward(cross_entropy(model(inputs), targets))
snapshot("同一 batch 第 1 次 backward")
g1 = param.grad.detach().clone()
backward(cross_entropy(model(inputs), targets))
snapshot("不清零，同一 batch 第 2 次 backward")
print(f"  第 2 次之后的梯度 == 第 1 次梯度的 2 倍: {torch.allclose(param.grad, 2 * g1, atol=1e-6)}")
print()
zero_grad(optimizer)
backward(cross_entropy(model(inputs), targets))
snapshot("先 zero_grad，同一 batch 再 backward（回到一次梯度）")
model.train()

print("========== 对照 2：torch.no_grad() 关闭梯度记录 ==========")
zero_grad(optimizer)
with torch.no_grad():
    loss_ng = batch_loss(model, train, generator)
print(f"torch.no_grad() 下前向 loss = {loss_ng.item():.4f} | loss.requires_grad = {loss_ng.requires_grad} | loss.grad_fn = {loss_ng.grad_fn}")
try:
    loss_ng.backward()
    print("  backward 成功（不应发生）")
except RuntimeError as e:
    print(f"  对它调用 backward 报错: {e}")
snapshot("no_grad 前向之后（没有新梯度）")
loss_det = batch_loss(model, train, generator).detach()
print(f"另一种关闭方式 loss.detach(): requires_grad = {loss_det.requires_grad}")
print()

print("========== 对照 3：验证 / 生成不记录梯度，也不更新参数 ==========")
import inspect
import validate
import generate
print("validate.evaluate 源码含 @torch.no_grad():", "@torch.no_grad()" in inspect.getsource(validate))
print("generate.generate 源码含 @torch.no_grad():", "@torch.no_grad()" in inspect.getsource(generate))
zero_grad(optimizer)
all_before = [p.detach().clone() for p in model.parameters()]
model.eval()
from validate import evaluate
tr, va = evaluate(model, train, val)
model.train()
unchanged = all(torch.equal(a, p.detach()) for a, p in zip(all_before, model.parameters()))
print(f"evaluate 返回 train {tr:.4f} / val {va:.4f}（未训练模型，仅 2 步更新后）")
print(f"evaluate 之后所有参数是否保持不变: {unchanged}")
snapshot("evaluate 之后")
