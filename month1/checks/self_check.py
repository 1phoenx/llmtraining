"""自检：一条命令重跑三项检查，并判断结果是否符合预期。

用法（任意目录）：
  python month1/checks/self_check.py

预期：
  形状   logits 最后一维 = 256（词表），final norm 最后一维 = 128（隐藏维）
  因果   全因果时早期位置变化 = 0；只有 block0 无遮罩时早期位置变化 > 0；取消共享权重后仍然 > 0
  梯度   backward 后 .grad 出现且参数不变；裁剪后全局范数 = 1 且参数不变；step 后参数改变且 .grad 保留；
         zero_grad 后 .grad 为 None；no_grad 前向的 loss 不能 backward
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(name):
    r = subprocess.run([PY, str(HERE / name)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit(f"{name} 运行失败")
    return r.stdout


results = []

out = run("shapes_check.py")
head = [l for l in out.splitlines() if l.startswith("LM head 输出 logits")][0]
norm = [l for l in out.splitlines() if l.startswith("final norm 输出")][0]
ok = "(32, 256, 256)" in head and "(32, 256, 128)" in norm
results.append(("形状: final norm (32, 256, 128)，logits (32, 256, 256)", ok))

out = run("causal_check.py")
vals = {}
for line in out.splitlines():
    if line.startswith("  A 全因果"):
        vals["A"] = float(line.split("早期变化 ")[1].split()[0])
    if line.startswith("  C "):
        vals["C"] = float(line.split("早期变化 ")[1].split()[0])
    if line.startswith("  D "):
        vals["D"] = float(line.split("早期变化 ")[1].split()[0])
ok = vals["A"] == 0 and vals["C"] > 1e-5 and abs(vals["C"] - vals["D"]) < 1e-9
results.append((f"因果: A={vals['A']:.6g}, C={vals['C']:.6g}, D={vals['D']:.6g}", ok))

out = run("gradient_observe.py")
ok = ("backward 是否改变了参数: False" in out
      and "裁剪是否改变了参数: False" in out
      and "step 是否改变了参数: True | step 是否改变了 .grad: False" in out
      and "第 2 次之后的梯度 == 第 1 次梯度的 2 倍: True" in out
      and "loss.requires_grad = False" in out)
results.append(("梯度: backward/裁剪不改参数, step 改参数但保留 .grad, 不清零会累加, no_grad 不记录", ok))

print("=== 自检结果 ===")
for text, ok in results:
    print(("通过  " if ok else "未通过") + "  " + text)
print()
print("通过之后，请不看笔记口头回答：")
print("1. 最终输出的形状是什么？最后一维 256 和隐藏维 128 分别是什么？")
print("2. 只有后面的 block 有因果遮罩，为什么前面位置仍可能看到未来 token？共享权重是原因吗？")
print("3. zero_grad、backward、裁剪、optimizer.step 各自改了 .grad 还是参数？")
print("4. 关闭梯度记录（no_grad）和 zero_grad 有什么区别？")
