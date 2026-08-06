# GPT2-xl:从零预训练一个 1.53B 模型

8×A800-80GB、FSDP2、FineWeb-Edu 10B token,26.6 小时训完 GPT-2 XL 规模的模型。
仓库的重点不是"训出了一个模型",而是**把吞吐从 23,304 tok/s 推到 118,083 tok/s(5.07×)的完整测量记录**——
每一步都有基线、有判据、有被否掉的方案。

> 实验里出现过更高的数字(最高 122,164 tok/s),但那些配置的 val loss 更差,已被 E1 判据否掉。
> 这里只报采纳配置的实测值 —— 挑一个"被拒绝的配置"的吞吐当标题数字,正是本仓库方法论第 1 条要避免的事。

| 指标 | 结果 |
|---|---|
| 参数量 | 1.5308B(d_model 1600 / 48 层 / 25 头 / 词表 32000 / ctx 1024) |
| 训练量 | 10B token(38,000 步 × 262,144 tok) |
| 最终 val loss | **2.5748** |
| 吞吐 / MFU | **118,083 tok/s / 43.45%**(6ND 口径) |
| 耗时 | 26.62 h |
| 峰值显存 | 18.79 GB/卡(`max_memory_allocated`) |

优化历程:**8.6% → 38.4% MFU**(修两个明确的错误:手写 O(S²) 注意力、未开算子融合),
再 **38.69% → 43.45%**(A/B/C 实验轮,+12.3% 吞吐同时 −5.18 GB)。

## 快速开始

```bash
uv sync                       # 见下面的 CUDA 注意事项
uv run torchrun --nproc_per_node=8 scripts/train_xl.py --run-name my-run \
  --train-data data/fineweb_train.bin --val-data data/fineweb_valid.bin \
  --vocab-size 32000 --context-length 1024 \
  --d-model 1600 --num-layers 48 --num-heads 25 --d-ff 4288 --tie-embeddings \
  --micro-batch 32 --grad-accum-steps 1 \
  --lr 2e-4 --min-lr 2e-5 --warmup-iters 1000 \
  --max-iters 38000 --cosine-iters 38000 \
  --compile --compile-scope root --loss-impl fused --optim-impl fused
```

这条命令和 `results/runs/xl-full/config.json` 记录的那次 26.6h 运行同配置,
只多了三个 A/B 轮采纳的开关(`--compile-scope root --loss-impl fused --optim-impl fused`)。

`--cosine-iters` 必须和 `--max-iters` 一起给,否则学习率会在中途就降到底。

训练产物默认落在 `--out-dir`(默认 `out/runs/`,已 gitignore)。`results/` 是手工归档的
`config.json` / `log.jsonl`,两个目录不会互相覆盖。

### ⚠️ CUDA 版本(换机器必踩)

本机驱动 CUDA 12.8,而 PyPI 默认的 torch 2.11 wheel 捆绑 CUDA 13 运行时,
装上之后 `torch.cuda.is_available()` 直接返回 False。`pyproject.toml` 里已配好
从 pytorch 官方 cu128 index 安装,不要手动 `pip install torch` 覆盖它。

实测环境:Python 3.13.14 / torch 2.11.0+cu128 / 8×A800-80GB(NVLink 400 GB/s)。

## 目录结构

```
gpt2xl/          模型与训练原语(TransformerLM / AdamW / cross_entropy / Tokenizer)
scripts/         训练、测量、验证脚本
docs/            方法论 4 篇 + 实战记录 2 篇,是这个仓库真正的产出
results/         102 个 run 的归档 config.json + log.jsonl,合计 2.8 MB(入库)
out/             脚本默认写入处:checkpoint、profiler trace、plot(不入库)
data/            软链,指向 tokenize 后的 token 流(见下)
```

### 数据与 checkpoint 不在仓库里

`data/*.bin` 和 `results/runs/xl-full-full` 是**软链**,指向:

```
/data/heyuhang/Mini-LLM-Systems/assignment1-basics/out/
├── data/fineweb_train.bin        19 GB   10B token 的训练流
├── data/fineweb_valid.bin        98 MB
└── runs/xl-full/                 24 GB   26.6h 那次运行的完整 checkpoint
```

合计约 70 GB,不可能入库。**`runs/xl-full/` 是不可复现的**(那次真实运行的权重),
其余都能用 `scripts/encode_fineweb.py` 重建。换机器时改这几个软链即可。

## 关键结论(细节见 docs/)

**采纳的 4 项**,合计 +12.3% 吞吐 / −5.18 GB:

| 开关 | 效果 |
|---|---|
| `--compile-scope root` | +6.2% 且省 0.29 GB,唯一"两头都赚"的改动 |
| `--optim-impl fused` | +3.9%,单项最大吞吐收益 |
| `--loss-impl fused` | −4.89 GB / +1.6%,等价性 Δloss 严格为 0 |
| FlashAttention + `torch.compile` | 基础项,合计 4.5× |

**测出来是正收益但被否掉的**,这部分比采纳的更有信息量:

- `--ac-every-n 2`:+11.7%(最大单项收益),但显存 19 → 56.76 GB,K=4 和关闭都 OOM。激活显存对检查点密度是超线性敏感的。
- **micro_batch 48/64**:+2.9~3.5% 吞吐,但等 token 预算下 val loss 差 0.10~0.23。**大 batch 在这个规模上是亏的**,详见 E1。
- fused loss 走 bf16 logits(不加 `.float()`):−10.75 GB / +2.5%,400 步轨迹门通过但只剩 18% 余量,且后半段有单向偏置——偏置会累积,噪声会抵消。
- 数据预取:被"GPU idle > 5%"的预注册判据挡住(实测 4.44%)。

### 方法论上的三条

1. **不要把不同实验的 Δ% 相加。** 每项各有自己的基线,叠加会静默地重复计算,而且加出来的数看着完全正常。只有对最终启动命令做端到端测量才算证据。
2. **写完判据先问:这个东西失败时,判据取什么值?** 一条失败时也会通过的判据不是弱证据,是零证据,而且它长得和强证据一模一样。
3. **"我把它排除在测量之外" ≠ "它没有发生"。** 把 checkpoint interval 设成 100000 让写盘落在计时窗口外,吞吐数字确实没受影响——但 45 个 run 各写了 18 GB,780 GB 是用 `du` 发现的。间隔大只意味着"很少",永远不意味着"不会"。

## 溯源与许可

模型与优化器实现来自 Stanford CS336 Assignment 1(MIT,Copyright 2025 Stanford
University,许可全文见 `LICENSE-CS336`),原仓库
[stanford-cs336/assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)
commit `a158843`。`gpt2xl/` 下的文件由该作业代码改写而来,包名从 `cs336_basics`
改为 `gpt2xl`;`model_xl.py` 是把手写注意力换成 FlashAttention 的版本
(等价性由 `scripts/check_model_xl_equiv.py` 验证)。

`scripts/`、`docs/`、`results/` 是本仓库的原创内容。

> 注意:`gpt2xl/` 里的部分文件构成 CS336 作业答案。MIT 许可允许再分发,但如果这个仓库要公开,
> 请考虑课程的学术诚信要求——那和版权是两件独立的事。
