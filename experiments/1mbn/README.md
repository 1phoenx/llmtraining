# 1MBN 的三份坐标能得多少分

2026 年 11 月 25 日，上海时间。一条肌红蛋白有 153 个氨基酸。如果把它在空间里转个方向，评分应该认出它还是同一个形状。如果把同一堆坐标分给错误的残基，文件照样能打开，评分应该掉下来。最后，用同一把尺子给一份只看过序列的模型回答打分。

| 输入 | 通过坐标文件解析 | 有可用 Cα 坐标的残基 | 覆盖率 | lDDT-Cα（0–1） |
| --- | --- | ---: | ---: | ---: |
| [实验坐标](controls/original.pdb) | 是 | 153/153 | 100% | 1.0000 |
| [整体绕 z 轴旋转 90°](controls/rotated.pdb) | 是 | 153/153 | 100% | 1.0000 |
| [把坐标随机分给不同残基](controls/shuffled.pdb) | 是 | 153/153 | 100% | 0.1174 |
| [DeepSeek-R1-Distill-Qwen-7B 的原始回答](model/output.txt) | 否 | 0/153 | 0% | 无法评分 |

![按残基顺序连接 Cα，比较原始、旋转和坐标错配的三组结构](results/backbones.png)

三幅图里的点来自同一份实验记录。按残基顺序连线之后，右图出现大量跨越整个分子的长连线。评分在三维坐标上计算，图中只展示投影。[完整评分表](results/scores.csv)

## 模型实际交了什么

本机缓存的 DeepSeek-R1-Distill-Qwen-7B 使用 Q4_K_M 量化权重。Apple M3 上的 llama.cpp b12676 离线执行了一次独立推理。输入只有去掉标题的氨基酸序列和文件格式要求。模型看不到名称、PDB 编号、坐标、聊天历史或文件，也没有搜索和折叠工具。温度为 0，种子为 20261125，输出上限为 9,216 token。[发送的完整请求](model/request.json) · [运行参数、权重与原答指纹](model/run.json)

模型正常结束，返回 511 个 token。原答只含六行以 ATOM 开头的文本，列了前五个位置和第 153 个位置，用省略号跳过中间。文字说用了标准三字母残基名，实际写的是单字母。单独取出代码块复核，也读不出可用的 Cα 坐标。第四行保留了这次失败，几何分记作 NA。这是对一个公开多年的已知样本的一次作答，训练期间模型是否见过该蛋白未知。[逐字原答](model/output.txt)

## 评分怎样看见形状

参考文件是 RCSB 的抹香鲸肌红蛋白 1MBN，实验方法为 X 射线衍射，分辨率 2.00 Å。链 A 从 1 到 153 的残基各有一个 Cα。Cα 是每个氨基酸主链上的一个碳原子，按顺序连起来就能看见主链的走向。实验文件单独保存，官方 FASTA 与原子记录中的残基身份逐位一致。[RCSB 条目](https://www.rcsb.org/structure/1MBN) · [实验 PDB 原件](data/reference.pdb) · [官方 FASTA](data/rcsb.fasta)

- **能否读取。** 按 PDB 固定列读取原子编号、残基编号和有限的三维坐标。允许整份回答外包一层 Markdown 代码围栏。按链 A、位置和残基名称匹配可用的唯一 Cα。覆盖率的分母固定为 153。
- **哪些距离要保留。** 在实测结构里选出相距小于 15 Å 的不同残基对，共 3,394 对，每对只计一次。对每一对，分别检查预测距离的误差是否小于 0.5、1、2、4 Å。通过的次数除以 13,576，得到全链的 lDDT-Cα。可解析但有坐标缺失的文件，缺失对计零。无法解析的文件记 NA。
- **对照怎样生成。** 旋转将每个点 `(x, y, z)` 变为 `(-y, x, z)`。错配使用固定种子 20261125 打乱坐标的归属，保留残基编号、名称和坐标点集合。错配后四个阈值下分别有 109、236、435、814 对通过。
- **怎样独立核对。** Gemmi 另读 RCSB 的 mmCIF，153 个 Cα 与 PDB 的对应坐标完全一致。NumPy 重新计算三份对照的距离矩阵，得到相同分数。本次使用 Cα 距离，不含侧链、配体或额外的立体化学检查。[lDDT 原论文](https://doi.org/10.1093/bioinformatics/btt473) · [独立核对记录](results/independent.json)

## 现有文本读取流程有没有丢掉坐标

把这份 PDB 实际送进本地 `month1/train.py` 的读取流程。代码按 UTF-8 解码，前 90% 建立字符表，然后分别把训练段和验证段转成整数。审计在两个张量都生成后截住，用同一张字符表解码并按原顺序拼回全文。

原件和还原件的 147,420 个字节完全相同。按记录类型、链、残基、原子名和替代位置逐一核对，1,216 条 ATOM 和 44 条 HETATM 记录共 1,260 个原子位置，缺失 0，新增 0，坐标变化 0。这个结论覆盖**该读取器在本文件上的编码和还原**。后续训练每次只抽 64 个字符的窗口，单个窗口实际包含多少结构上下文是另一个问题。[还原后的 PDB](data/after-month1-loader.pdb) · [审计结果与读取器指纹](results/cleaning.json)

## 给后续配比实验留下的基线

用同一份冻结的 7B 权重和自带分词器，测了项目已有的 Tiny Shakespeare 英文验证段。取验证段起点后的 16,384 个字符，评估其中前四个 512-token 窗口。按该版本程序的计数，每窗贡献 255 个下一 token 目标，总计 1,020 个。平均验证 loss 为 **3.989024 nats/token**，困惑度 **54.0022**。这份小样本方便以后在同一文本上复测。它属于英文戏剧，对中文对话能力还没有测量。[固定验证文本](data/language-validation.txt) · [范围、指纹与结果](results/language.json) · [原语料](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)

本次新增训练 token 为零，训练配比没有定义。后续每个已有检查点按训练时的同一分词器，分别登记自然语言、独立蛋白序列和结构文件三个互斥来源的实读 token 数。结构文件内的序列随该文件计一次。配比比较需要同底座、同总训练量、同训练顺序的检查点以及纯文本继续训练对照。比较训练顺序时，保持三类 token 总数相同。

暂将语言保留的允许退步定为相对匹配的纯文本继续训练对照，困惑度最多上升 2%，等价于平均 loss 差不超过 0.01980 nats/token。正式判断需要有代表性的留出文本、按家族隔开的多种天然蛋白、垂类模型同题得分和复跑波动。本轮没有相匹配的继续训练对照，现有结果还不能归因于结构文件质量或选出最佳配比。

## 在 VS Code 的终端复跑

从本实验目录执行。前两条命令只依赖 Python 3.8 或更高版本的标准库。第一条从原始 PDB 重建对照，并给封存的模型原答打分。第二条重读原件和还原件，核对清洗审计。

```sh
python3 evaluate.py --out ./replay
python3 audit_loader.py
```

要独立复算三组距离分，可在装有 Gemmi 和 NumPy 的 Python 环境下执行以下命令。脚本会和封存的评分逐一比对。要重画图，在装有 Matplotlib 和 NumPy 的环境下运行 `python3 plot.py`。

```sh
curl -fLsS https://files.rcsb.org/download/1MBN.cif -o ./replay/1MBN.cif
python3 verify.py ./replay/1MBN.cif
```

要重放模型输入，可用 llama.cpp b12676，把 `MODEL_GGUF` 指向与运行记录中 SHA-256 相同的权重。先在一个终端启动本地服务，再在另一个终端发送保存的请求。不同硬件或运行时版本可能得到不同的文本。下列命令把新回答保存在 replay 目录里。

```sh
llama-server --model "$MODEL_GGUF" --alias deepseek-r1-7b-local --offline --host 127.0.0.1 --port 18253 --ctx-size 12288 --parallel 1 --reasoning off --reasoning-budget 0 --no-webui
```

```sh
curl -fsS --noproxy '*' -H 'Content-Type: application/json' --data-binary @model/request.json http://127.0.0.1:18253/v1/chat/completions > ./replay/model-response.json
```

同一权重的语言验证命令如下。要重新审计实际 Month 1 读取器，可在其原有 PyTorch 环境运行 `python3 audit_loader.py --loader ../../month1/train.py`，原读取器的指纹在审计结果中。

```sh
llama-perplexity --model "$MODEL_GGUF" --offline --file data/language-validation.txt --ctx-size 512 --chunks 4 --batch-size 512 --ubatch-size 512 --no-warmup --ppl-output-type 1
```
