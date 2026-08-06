# 实战:在 8×A800 上从零训练 GPT-2 XL(1.53B)

> 学习笔记 · 主题:**真实训练复盘(Training Run Postmortem)**。前置阅读:[GPU 性能测量方法论](./GPU性能测量方法论.md)、[单 GPU 优化方法论](./单GPU优化方法论.md)、[分布式多卡训练方法论](./分布式多卡训练方法论.md)。
>
> 前三篇是方法论,这一篇是**把方法论拿去真实跑一次**的完整记录:1.53B 参数、10B token、8 卡 FSDP2、26.6 小时。重点不在"训出了一个模型",而在中间那次**把 MFU 从 8.6% 拉到 38.4%(4.5×,均按 6ND 口径)、把预计 5 天压到 26.6 小时**的诊断过程——以及事后回看仍然存在的短板。
>
> 所有数字都来自本次运行的日志与实测,可复现路径在文末。

---

## 目录

1. [任务设定与最终结果](#1)
2. [模型配置:怎么对齐"XL 尺寸"](#2)
3. [数据:10B token 从哪来](#3)
4. [训练栈:四件大模型才需要的改造](#4)
5. [冒烟测试:先验证四件事](#5)
6. [性能诊断实录:8.6% → 38.4% MFU](#6)
7. [MFU 到底怎么算(三种口径)](#7)
8. [全量训练:完整指标记录](#8)
9. [模型评测:ppl 13.09 与 MMLU 25.4%](#9)
10. [遗留短板(按价值排序)](#10)
11. [下一步:优化实验清单 + D/N=20 计划](#11)
12. [可复现命令](#12)

---

<a name="1"></a>
## 1. 任务设定与最终结果

**目标**:把已完成的 CS336 A1/A2 代码复用到一次真实训练——不是解作业题,而是验证"8 卡 FSDP 在 1.5B 上不 OOM、loss 正常下降、checkpoint/resume 可用"的完整工程链路。首要目标是**跑通**,不是压榨极致性能。

| 项 | 值 |
|---|---|
| 参数量 | **1.5308B**(含 tied embedding 51.2M) |
| 非 embedding 参数 | 1.4796B |
| 训练数据 | FineWeb-Edu sample-10BT,**10.14B token** |
| 实际消耗 token | **9.96B**(38000 步 × 262144) |
| **D/N** | **6.51**(Chinchilla 最优是 20,本次属欠训) |
| 硬件 | 8×A800-80GB |
| 总算力 | 9.15e19 FLOP(6ND) |
| **wall-clock** | **26.62 小时** |
| 吞吐 | **104,274 tok/s**(瞬时,末段) |
| **MFU** | **38.4%**(6ND 口径) |
| 峰值显存 | ~35 GB/卡(44.5 GB 实测上限) |
| **最终 val loss** | **2.5748**(ppl 13.13) |
| 独立复测 ppl | **13.09**(204.8 万 token) |
| MMLU 0-shot | 25.38%(随机 25%) |
| MMLU 5-shot | 25.32% |

一句话总结:**系统层面成功,能力层面受限于数据量**。ppl 13 说明语言建模学到了(生成流畅英文),MMLU 贴随机说明事实知识没学到——这两种能力的数据需求差一个量级。

---

<a name="2"></a>
## 2. 模型配置:怎么对齐"XL 尺寸"

```
d_model=1600, num_layers=48, num_heads=25, d_ff=4288
vocab_size=32000, context_length=1024, rope_theta=10000, tie_embeddings=True
```

几个决策的理由:

**`d_ff=4288` 而不是 4×d_model=6400。** 本模型 FFN 用 SwiGLU,有**三个**权重矩阵(w1/w2/w3)而非标准 Transformer 的两个。要让参数量与 `4d` 的两矩阵 FFN 对齐,取 `d_ff ≈ 8d/3 ≈ 4267`,再向上圆整到 64 的倍数得 4288。**直接照抄 4× 会让 FFN 参数多 50%。**

**`num_heads=25`** 让 `d_head = 1600/25 = 64`,是 FlashAttention 友好的经典头维度。

**`tie_embeddings=True`** 让输入 embedding 与输出 lm_head 共享权重,省 51.2M 参数(词表 32000 × 1600)。在 1.5B 规模上这只占 3.3%,但对小模型是显著的。

参数量分解(实测):

| 组成 | 量 |
|---|---|
| embedding(tied,只算一份) | 51.2M |
| 每层 attention(4×d²) | 10.2M |
| 每层 FFN(3×d×d_ff) | 20.6M |
| 每层合计 | 30.8M |
| 48 层 | 1479.6M |
| **总计** | **1530.8M** |

> ⚠️ **与官方 GPT-2 XL 的差异**:官方是 1.5B / 词表 50257 / 标准 GELU FFN。本模型词表 32000、SwiGLU、RoPE、RMSNorm——是"XL 尺寸的现代架构",不是 GPT-2 XL 的复刻。ppl 因此**不能跨模型比较**(见 §9)。

---

<a name="3"></a>
## 3. 数据:10B token 从哪来

**语料**:FineWeb-Edu `sample/10BT`(28.5 GB parquet,14 文件),经教育质量分类器筛过的网页文本,同规模下比原始 CommonCrawl 训练效果好。

**tokenizer 复用了 OpenWebText 上训的 owt-32k**,没有重训。理由:BPE 学的是英语子词的统计规律,OWT 和 FineWeb 同为英文网页文本,跨数据集迁移的损失很小。重训一个 32k BPE 要几小时,换来的压缩率提升有限——这是个明确的成本/收益取舍。

**产物**(uint16 二进制流,`np.memmap` 直读):

| 文件 | 大小 | token 数 |
|---|---|---|
| `fineweb_train.bin` | 20.29 GB | 10,143,806,583 |
| `fineweb_valid.bin` | 101.9 MB | 50,973,902 |

用 uint16 而非 uint32 是因为词表 32000 < 65536,**直接省一半磁盘和一半 IO 带宽**。编码时断言 `ids.max() < 65536` 兜底。文档之间用 `<|endoftext|>`(id 0)分隔。

---

<a name="4"></a>
## 4. 训练栈:四件大模型才需要的改造

A1 的 `scripts/train.py`(DDP-aware 的完整训练循环:cosine schedule、梯度裁剪、checkpoint、memmap、bf16 autocast)**为 1.5B 缺四样**。新建 `scripts/train_xl.py`,不动已 tag 的作业脚本:

> 那份 `train.py` 属于 A1 作业、未随本仓库抽取带过来,本节引用它只是为了说明 `train_xl.py` 补了哪四样。

### 4.1 FSDP2 分片

```python
# 每个 block 单独 shard,最后对 root 再 shard 一次
for block in model.layers:
    fully_shard(block, mp_policy=MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
fully_shard(model, mp_policy=...)
```

分层包裹是 FSDP2 的标准用法,**目的是启用自动预取**:root 的 forward 开始时就能预取第 0 层的参数,第 i 层计算时预取第 i+1 层——这就是[多卡篇](./分布式多卡训练方法论.md)讲的"通信与计算重叠"。

`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` 是**真·低精度存储**,不是 autocast。区别很关键:autocast 只提速不省显存(参数仍是 fp32,反而多存 bf16 副本),而这里参数分片本身就以 bf16 保存;`reduce_dtype=fp32` 保证梯度 all-reduce 在 fp32 累加,避免 bf16 累加的精度损失。

> ❌ **A2 自研的 `fsdp.py` 不能用于真实 1.5B**——它是教学实现,全权重不释放(正是"朴素 FSDP 不省显存"那个负结果的来源),没有预取和重叠。

### 4.2 激活检查点

```python
class CheckpointedBlock(nn.Module):
    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=False)
```

必须在 shard **之前**包裹。实测证明这一项是**强制的**,不是可选优化(§6.1)。

### 4.3 梯度累积

`--grad-accum-steps`,循环内累积 `loss/accum` 再 backward。最终配置实际用的是 `accum=1`(micro_batch 32 已经够大),但机制留着以便未来加长上下文。

### 4.4 分片 checkpoint / resume

1.5B 分片模型不能用 A1 的整体 `torch.save`。改用 `torch.distributed.checkpoint`(DCP)+ `get_state_dict`/`set_state_dict`,每 rank 存自己的分片。

### ⚠️ 踩坑:梯度裁剪必须换 API

```python
# ❌ 仓库里的 gradient_clipping 只算本地分片的范数 → 全局范数错误
# ✅ DTensor-aware,内部会跨 rank 归约
grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

`nn_utils.py::gradient_clipping` 用 `torch.sqrt(sum(g.pow(2).sum() for g in grads))`,在 FSDP 下每张卡只看到自己那 1/8 的梯度,算出的范数偏小约 √8 倍,**裁剪会失效**。自研 AdamW 反而没问题——它全是 pointwise 操作,DTensor 天然支持。

---

<a name="5"></a>
## 5. 冒烟测试:先验证四件事

全量跑 26 小时,配置错一个字符就浪费一天。先跑 200 步验证:

| 验证项 | 结果 |
|---|---|
| 8 卡 FSDP 不 OOM | ✅ 9.7 GB/卡 |
| loss 正常下降 | ✅ 9.64 → 6.03(初始 ln(32000)=10.37) |
| val 与 train 一致 | ✅ val 6.01 vs train 6.03 |
| checkpoint 写出 | ✅ 18 GB DCP 分片 |
| **resume 不跳变** | ✅ step 200 loss 6.0299 → step 205 loss 5.9666 |

**resume 那一项是最容易被跳过、也最容易出错的。** 只有 loss 在断点前后连续,才说明模型权重、优化器状态(m/v)、以及 LR schedule 的步数**三者都正确恢复**了。只恢复权重的 resume 会让 loss 先跳高再慢慢降回来——很多人以为那是正常的"重新预热",其实是优化器状态丢了。

> 踩坑:`ls out/runs/xl-smoke/ckpt/*.metadata` 报 "No such file" 是**假警报**——DCP 的 `.metadata` 是点号开头的隐藏文件,shell glob 默认不匹配。checkpoint 是完好的。

---

<a name="6"></a>
## 6. 性能诊断实录:8.6% → 38.4% MFU

这是本次运行最有价值的部分。冒烟测试时吞吐只有 **21,061 tok/s**(6ND 口径 MFU ≈ 7.75%),随后 §6.2 定到 micro-batch=32 的 **23,304 tok/s / MFU 8.6%** 作为优化基线——照这个速度全量要跑 **5 天**。本节标题和 §6.4 的 4.5× 都以后者为分母。

> 勘误:此处原写作"吞吐只有 21,061 tok/s,反推 MFU ≈ 8.6%",把两个数字串到一起了。8.6% 是 23,304 tok/s 的 6ND 值(即 §6.4 表格的基线行),21,061 的 6ND 值是 7.75%。标题的 8.6% → 38.4% 和 4.47× 本身自洽(104,274 / 23,304),口径全程是 6ND,只有这句的归属写错。

### 6.1 第一步:先排除不是瓶颈的东西

做了一轮 micro-batch 扫描(A1 原版注意力):

| 配置 | micro_batch | tok/s | 峰值显存 | 状态 |
|---|---|---|---|---|
| ac_mb4 | 4 | 18,784 | 19.1 GB | ok |
| ac_mb8 | 8 | 20,925 | 24.2 GB | ok |
| ac_mb16 | 16 | 22,537 | 34.6 GB | ok |
| ac_mb32 | 32 | 23,304 | 56.8 GB | ok |
| noac_mb4 | 4 | — | — | **OOM** |
| noac_mb8 | 8 | — | — | **OOM** |
| noac_mb16 | 16 | — | — | **OOM** |

**两个结论一次拿到:**

1. **micro_batch 放大 8 倍(4→32),吞吐只涨 24%。** 说明瓶颈**不是** kernel 启动开销、也不是算术强度不足——不然放大 batch 会有接近线性的收益。这排除了"调 batch size 就能解决"的可能。
2. **关掉激活检查点,连 micro_batch=4 都 OOM**(`71.08 GiB in use`,还差 400 MiB)。48 层全量激活装不下 80GB。**激活检查点在 ctx=1024 / 1.5B 这个规模是强制的,不是权衡项。**

### 6.2 第二步:定位真凶

排除了显存和 batch,剩下的嫌疑就是**注意力实现**。A1 的手写注意力做了这些事:

```
显式构造 (B, H, 1024, 1024) 的分数矩阵 → 显式 tril 掩码 → 转 fp32 做 softmax
```

`32 × 25 × 1024 × 1024 × 4 bytes ≈ 3.2 GB` 的中间张量,**每层每次前向都要写一遍读一遍**。这是典型的访存受限——正是[单卡篇](./单GPU优化方法论.md) §5 讲的 FlashAttention 要解决的问题。

### 6.3 第三步:替换 + 验证等价性

新建 `gpt2xl/model_xl.py`(当时叫 `cs336_basics/model_xl.py`),与 A1 的 `model.py` **逐字节相同,只换注意力一处**:

```python
def scaled_dot_product_attention(Q, K, V, is_causal=True):
    return F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)
```

**改完先证明等价,再谈速度。** 写了 `scripts/check_model_xl_equiv.py`,同权重同输入对拍:

```
logits max|Δ| = 9.090e-07    loss Δ = 0.000e+00    grad-norm Δ = 0.000e+00
```

> ⚠️ **踩坑(值得记):** 直接换会报
> `RuntimeError: Expected query, key, and value to have the same dtype, but got query.dtype: float ... value.dtype: c10::BFloat16`
>
> 根因:RoPE 的 cos/sin 缓存是 fp32 buffer,`q * cos` 把 bf16 的 q、k **提升成了 fp32**,而 v 仍是 bf16。A1 的手写注意力恰好掩盖了这个问题——它自己就在内部 `scores.to(torch.float32)`。修法是 `q = self.rope(q, pos).to(v.dtype)`。
>
> **这类 bug 只在换实现时暴露**:旧实现对 dtype 不敏感,新实现严格校验。

### 6.4 结果:4.5×

| 配置 | tok/s | 峰值显存 | 相对基线 |
|---|---|---|---|
| A1 注意力 mb32(基线) | 23,304 | 56.8 GB | 1.00× |
| Flash mb16 | 63,142 | 32.4 GB | 2.71× |
| Flash mb32 | 68,649 | 44.5 GB | 2.95× |
| Flash+compile mb16 | 59,974 | 32.6 GB | 2.57× |
| **Flash+compile mb32** | **86,988**\* | 44.9 GB | 3.73×\* |
| **实际全量运行(瞬时)** | **104,274** | ~35 GB | **4.47×** |

\* 扫描脚本报的是**累计平均**吞吐,只跑 25 步,`torch.compile` 的首步图捕获成本被平摊进去了,严重低估。

**注意 Flash 顺带把显存从 56.8 GB 降到 44.5 GB** —— 不构造 S² 分数矩阵,省的既是时间也是显存。这是"算法上消除 O(S²)"和"重算换显存"的区别:后者是权衡,前者是净胜。

### ⚠️ 6.5 方法论教训:累计平均吞吐会骗人

`train_xl.py` 记录的 `tok_per_s` 是**从第 0 步开始的累计平均**。对比一下:

| 口径 | 值 |
|---|---|
| 扫描脚本报告(25 步累计平均) | 86,988 |
| 全量运行日志末尾(38000 步累计平均) | 103,953 |
| **末段瞬时**(step 37000→38000) | **104,274** |

25 步的累计平均把 compile 的图捕获成本(几十秒)摊到很少的步数上,**低估了 22%**。差点因此得出"compile 在 mb16 上是负优化"的错误结论(59,974 < 63,142)——那其实也是同一个假象。

**正确做法:用两个相邻检查点的 wall-clock 差算瞬时速率。**

```python
dt = late['wall'] - early['wall']
tok = (late['step'] - early['step']) * micro_batch * ctx * world_size
inst = tok / dt
```

任何带预热成本的优化(compile、cudagraph、autotune)都会被累计平均污染。这和[测量篇](./GPU性能测量方法论.md)"不做 warmup 的计时全是噪声"是同一个道理的两面。

---

<a name="7"></a>
## 7. MFU 到底怎么算(三种口径)

MFU(Model FLOPs Utilization)= 模型**有效**算力 / 硬件峰值算力。分母好说,分子有三种常见口径,**差异能到 13 个百分点**,所以报 MFU 必须说口径。

**分母**:A800 BF16 峰值 312 TFLOP/s × 8 卡 = **2496 TFLOP/s**。

### 口径一:6ND(最通用)

```
FLOPs/token = 6N     # 2N 前向 + 4N 反向
```

`2N` 来自"每个参数在前向做一次乘一次加";反向是前向的 2 倍(要算输入梯度和权重梯度)。

```
6 × 1.5308e9 × 104,274 = 9.58e14 FLOP/s
9.58e14 / 2496e12 = 38.4%
```

### 口径二:6ND + 注意力二次项

`6N` 只数矩阵乘,漏了注意力里 `QKᵀ` 和 `·V` 这两个**不含参数**、但随序列长度平方增长的运算:

```
额外 = 12 × L × s × d = 12 × 48 × 1024 × 1600
```

```
(9.58e14 + 9.85e13) / 2496e12 = 42.3%
```

ctx=1024 时这项占 10%。**ctx 拉到 8192 时它会占近半,那时用 6ND 会严重低估。**

### 口径三:HFU(Hardware FLOPs Utilization)

激活检查点意味着前向被算了**两次**,所以硬件实际执行的 FLOPs 是 `8N`(2N 原前向 + 2N 重算 + 4N 反向):

```
8 × 1.5308e9 × 104,274 / 2496e12 = 51.2%
```

### 本次运行三种口径对照

| 口径 | 公式 | 值 |
|---|---|---|
| **MFU(6ND)** | 6N | **38.4%** |
| MFU(含注意力项) | 6N + 12Lsd | 42.3% |
| HFU(含重算) | 8N | 51.2% |

**该报哪个?** 6ND 最保守也最通用,跨论文可比,本文对外统一用它。但要理解:HFU 51% 说明**硬件其实相当忙**,MFU 38% 与它的差额(13 个点)就是激活检查点付出的"重算税"——**这笔税是为了能跑起来而必须交的**(§6.1 证明了不交就 OOM)。

参考区间:1.5B 规模 + FSDP + 激活检查点,35-40% 是健康的;<25% 说明通信没重叠好。

---

<a name="8"></a>
## 8. 全量训练:完整指标记录

### 超参

| 参数 | 值 | 说明 |
|---|---|---|
| micro_batch | 32 | 每卡每次 |
| grad_accum_steps | 1 | |
| **全局 batch** | **256 序列 = 262,144 token/步** | 32×1×8 |
| max_iters | 38000 | 10e9 / 262144 ≈ 38000 |
| lr | 2e-4 → 2e-5 | cosine |
| warmup_iters | 1000 | |
| weight_decay | 0.1 | |
| betas | (0.9, 0.95) | 大模型常用,β₂ 比默认 0.999 小 |
| grad_clip | 1.0 | |
| seed | 42 | |
| eval_interval | 1000 | 16 batch |
| checkpoint_interval | 2000 | |

`lr=2e-4` 比小模型常用的 5e-3 低一个量级——**学习率应随模型规模下调**,这是保守但稳妥的选择。

### val loss 曲线(每 2000 步)

| step | val_loss | ppl | | step | val_loss | ppl |
|---|---|---|---|---|---|---|
| 2000 | 3.4848 | 32.62 | | 22000 | 2.6729 | 14.48 |
| 4000 | 3.1471 | 23.27 | | 24000 | 2.6551 | 14.23 |
| 6000 | 3.0083 | 20.25 | | 26000 | 2.6368 | 13.97 |
| 8000 | 2.9223 | 18.58 | | 28000 | 2.6203 | 13.74 |
| 10000 | 2.8630 | 17.51 | | 30000 | 2.6065 | 13.55 |
| 12000 | 2.8168 | 16.72 | | 32000 | 2.5945 | 13.39 |
| 14000 | 2.7792 | 16.11 | | 34000 | 2.5856 | 13.27 |
| 16000 | 2.7483 | 15.62 | | 36000 | 2.5792 | 13.19 |
| 18000 | 2.7204 | 15.19 | | **38000** | **2.5748** | **13.13** |
| 20000 | 2.6961 | 14.82 | | | | |

**曲线单调、平滑、无 spike。** 最终 train loss 2.5454 vs val 2.5748,差 0.03 —— 在 10B token 上训 1.5B 基本没有过拟合空间(每个 token 只见过一次)。

**注意末段的收益递减**:最后 4000 步(34000→38000,占总时长 10%)只把 val loss 降了 0.011,ppl 从 13.27 到 13.13。这是欠训模型的典型形态——不是"快收敛了",而是**在当前数据量下 cosine 已经退火到底**。要继续降只能加数据(§11)。

### 稳定性

| 项 | 结果 |
|---|---|
| loss spike | 0 次 |
| NaN/Inf | 0 次 |
| OOM | 0 次 |
| 中断/重启 | 0 次 |
| checkpoint 写入 | 19 次 |

---

<a name="9"></a>
## 9. 模型评测:ppl 13.09 与 MMLU 25.4%

基座模型(未做指令微调)只适合**似然类评测**——不要它生成答案,只让它给候选打分。写了 `scripts/eval_base.py`,单卡 bf16(1.5B 推理只要 ~3GB)。

### 9.1 Perplexity:兼作端到端校验

固定非重叠窗口遍历 val(而非随机采样,保证可复现):

```
loss 2.5719   ppl 13.09   (2,048,000 token)
```

训练日志记的 val_loss 是 2.5748,**差 0.003**。这个吻合本身有价值:它端到端验证了 **DCP 分片 → 单文件导出 → 权重加载 → tokenizer** 四个环节都没出错。差值来自采样方式(训练里是 16 个随机窗口,这里是 2000 个确定性窗口)。

> ⚠️ **ppl 不能跨模型比较。** 它依赖 tokenizer:词表越小、切得越碎,每 token 信息量越低,ppl 天然越低。本模型用 32k 自训词表,和 50257 词表的官方 GPT-2 XL 的 ppl 数字**没有可比性**。ppl 只能用来比"同 tokenizer 的不同 checkpoint"。

### 9.2 MMLU:14,042 题全量

四选项分别算 `logP(选项 | 问题)` 取 argmax。标准 Hendrycks prompt 格式。

| 设置 | 准确率 | 随机基线 | 耗时 |
|---|---|---|---|
| 0-shot | **25.38%** | 25% | 11.3 min |
| 5-shot | **25.32%** | 25% | 16.9 min |

**落在随机水平上。这符合预期,不是 bug:**

| 模型 | MMLU |
|---|---|
| 随机 | 25% |
| GPT-2 XL(1.5B,官方) | ~26-27% |
| Pythia-1.4B | ~26% |
| **本模型(1.53B / 10B token)** | **25.4%** |

同规模的公开模型也都在噪声带内。**MMLU 要求的知识密度在 1.5B × 10B token 这个规模上还没涌现。**

### 9.3 三个值得读出来的细节

**(1) 5-shot 没帮助,甚至略降(25.38% → 25.32%)。** few-shot 提升依赖 in-context learning,而这个能力要更大规模/更多数据才稳定出现。现在模型没从示例里学到"选字母"的任务格式,只是被 5 倍长的 prompt 稀释了。**这是比总分更强的欠训信号。**

**(2) per-subject 排名完全不稳定。** 0-shot 里 college_computer_science 拿 38%(最高),5-shot 里它掉出前五,换成 anatomy 32.6%;abstract_algebra 0-shot 只有 17%,显著低于随机。100-200 题的子集上 ±5% 都在采样噪声内——**这些学科排名不反映任何真实能力差异**。真在学知识的模型会呈现跨设置一致的学科梯度,这里没有。

**(3) sum 与 length-normalized 两种口径数值完全相同。** 因为 " A"/" B"/" C"/" D" 在 owt-32k 里都是单 token,长度归一化退化成恒等操作。脚本保留了这个区分,换 tokenizer 或改成对完整选项文本打分时才会分开。

### 9.4 结论

**ppl 13.09 + MMLU 25.4% 拼在一起说明:模型学到了语言建模,没学到可被 MMLU 探测的事实知识。** 生成结果印证这点——英文流畅连贯但事实错误。想让 MMLU 动起来,**唯一有效的杠杆是加数据量**(往 D/N=20 走),而不是调评测方式或超参。

---

<a name="10"></a>
## 10. 遗留短板(按价值排序)

复盘时区分**实测确认**和**推算未验证**——后者是下一轮实验的候选。

### 🔴 1. FSDP 通信开销从未测量(最大盲区)

整个运行**没有取过一次 `torch.profiler` trace**。因此:all-gather / reduce-scatter 占多少时间、预取是否真的重叠上了、38.4% MFU 里有多少损失在通信上——**全都不知道**。

MFU 从 8.6% 修到 38.4% 靠的是"排除法 + 换实现",而不是看 trace。这次运气好(瓶颈够明显),但方法上是**倒着做的**:[测量篇](./GPU性能测量方法论.md)的第一条就是"先测量再优化"。**这是下一轮最该补的一项。**

### 🔴 2. 从不记录 grad norm

`clip_grad_norm_` 的返回值就是全局梯度范数,**已经算出来了却没有记进日志**。grad norm 是 loss spike 和发散的**领先指标**——它通常在 loss 出问题前几十步就开始异常。本次运行很稳所以没吃亏,但换更高 lr 或更大模型时,这是排查发散的第一手数据。改动成本:一行。

### 🟠 3. cross_entropy 实现浪费显存

`nn_utils.py::cross_entropy` 显式构造了多个全尺寸中间张量:

```python
logits = logits - logits.amax(dim=-1, keepdim=True)      # 全尺寸副本 1
log_sum_exp = torch.log(torch.exp(logits).sum(dim=-1))   # 全尺寸副本 2(exp)
target_logits = torch.gather(...)
```

logits 本身是 `32 × 1024 × 32000 × 4 bytes(fp32)≈ 4.2 GB`,几个副本叠起来推算约 **14.7 GB,占峰值显存 ~42%**。`F.cross_entropy` 是融合实现,不产生这些中间量。

> ✅ **已实测,推算的绝对值偏低、占比偏高错了方向**(A2 memory snapshot,详见《实战-训练优化实验记录》§5.2):
> 峰值时刻同时存活的大块是 1×8000 MB + 2×4000 MB + 1×1000 MB,loss 相关合计 **≈16 GB**;
> 但重放出的峰值是 **21.07 GB** 而不是原先假设的 ~35 GB,所以占比是 **~76%**,不是 42%。
> 换句话说:这一项比文档写的更严重——它几乎**就是**峰值本身。
> 后续 B3 实测换成 `F.cross_entropy` 后 `max_memory_allocated` 从 23.97 GB 降到 **19.08 GB(−4.89 GB)**,方向一致。
>
> 教训:显存推算容易只算分子(中间张量)不算分母(真实峰值),两个数都错的时候"占比"可能看起来还挺合理。

### 🟠 4. 优化器 3,045 次 kernel 启动/步

自研 AdamW 对每个参数张量做 7 个独立的 pointwise 操作,435 个张量 × 7 = **3,045 次 kernel 启动**,每步都来一遍。`torch.optim.AdamW(fused=True)` 或 `foreach=True` 能把它压到几十次。1.5B 规模下这被计算掩盖了大半,但**模型越小、这项占比越高**。

> ✅ **已实测,而"被计算掩盖了大半"这句是错的**:换成 `fused=True` 后吞吐 **+3.9%**(105,138 → 109,227 tok/s),是本轮单项收益最大的一项。
> A1 的 profiler 独立给出同一个数:`AdamW.step` 占 3.90% CUDA 时间。**两个测量吻合说明这部分开销几乎完全暴露**——优化器在反向结束之后才跑,那个时间点没有别的计算可以掩盖它。
> 教训:"会被计算掩盖"要看那份开销**处在时间轴的什么位置**,不能只看它占总量的比例。前向/反向里的访存能被掩盖,step 阶段的 kernel 启动掩盖不了。
> 附带一个被证伪的预判:原以为 fused 内核可能不支持 FSDP2 的 DTensor 参数,**实测可用**。

### 🟠 5. 数据加载全程阻塞

`get_batch` 在主线程里做 32 次 memmap 随机读 + `.astype(int64)` + 同步 `.to(device)`。没有 pinned memory、没有 prefetch、没有 DataLoader worker。**GPU 在等数据时是空转的。** 影响多少?没测——同样需要 profiler。

> ✅ **已实测,这一条基本是空担心**(A1 profiler trace):GPU busy 占 timeline **95.56%**,idle 只有 **4.44%**,而且最大的几个 gap(~21 ms × 4)是 profiler 自己的 step 边界,真实 idle 还要更低。
> 也就是说 1.5B / ctx=1024 这个尺度下,单步计算量足够大,**数据加载被计算掩盖了**。
> 实验记录里 B5(prefetch)因此按预先写好的判据(idle < 5% 则跳过)**放弃执行**——这条缺点在当前配置下不值得修。
> 但它是**尺度相关**的:模型更小或 ctx 更短时,同样的加载开销占比会上升。

### 🟡 6. checkpoint 单点覆盖

19 次保存全写同一个 `ckpt_dir`。**如果在写入过程中崩溃,唯一的 checkpoint 就损坏了,26 小时归零。** 应该轮转 2-3 份或按 step 命名。这是纯运维风险,不影响性能。

### 🟡 7. 欠训(D/N = 6.51)

Chinchilla 最优是 D/N ≈ 20。本次只有 6.51,**算力用在了"参数够大但见的数据不够"上**。这不是 bug 而是刻意的范围选择(先跑通),但它是 MMLU 贴随机的直接原因。

### ✅ 已在本次修掉的

- 手写注意力的 O(S²) 分数矩阵 → FlashAttention(4.47× 提速,显存 -12 GB)
- 每步重新分配 causal mask → `is_causal=True` 内建
- 未启用算子融合 → per-block `torch.compile`

---

<a name="11"></a>
## 11. 下一步:优化实验清单 + D/N=20 计划

### 阶段 A:先补测量(前置,不做优化)

**在动任何代码之前先取 trace**,否则又是倒着做。

| # | 实验 | 产出 | 成本 |
|---|---|---|---|
| A1 | `torch.profiler` 取 20 步 trace,导出 chrome trace | 计算/通信/空闲的时间三分 | ~10 min |
| A2 | memory snapshot 取一步完整迭代 | 验证 §10.3 的 14.7 GB 推算(结果:推翻,实际 ~16 GB / 76%) | ~10 min |
| A3 | 用 §6.5 的方法建立瞬时吞吐基线 | 后续实验的对照基准 | 复用日志 |

A1 要回答的具体问题:all-gather 是否与前向计算重叠?reduce-scatter 是否与反向重叠?GPU 有多少 idle gap(数据加载暴露出来的)?

### 阶段 B:低风险高确定性的改动

按"改动成本 / 预期收益"排序,**每项单独测,不要一次改多个**:

| # | 改动 | 预期 | 风险 |
|---|---|---|---|
| B1 | 日志加 grad norm | 可观测性(非性能) | 无 |
| B2 | checkpoint 轮转命名 | 消除单点风险 | 无 |
| B3 | `cross_entropy` → `F.cross_entropy` | 省显存(A2 验证量级)| 低,需对拍 loss |
| B4 | AdamW → `fused=True` | 减 kernel 启动 | 低,需对拍收敛 |
| B5 | 数据加载加 pinned memory + prefetch | 填掉 idle gap(A1 定量) | 低 |

**B3/B4 必须先对拍数值等价**,方法同 §6.3 的 `check_model_xl_equiv.py`——同权重同输入,比 loss 和 grad norm。这次换注意力就是靠这个流程才敢上全量。

### 阶段 C:需要实验判断的

| # | 实验 | 问题 |
|---|---|---|
| C1 | 激活检查点粒度扫描(每层 / 每 2 层 / 每 4 层) | B3 省下显存后,能否少检查点几层换速度?HFU 与 MFU 的差额能收窄多少? |
| C2 | micro_batch 在 Flash 下重扫(32 / 48 / 64) | 显存降到 35 GB 后还有 45 GB 空间,能否放大 batch? |
| C3 | 全模型 compile vs per-block compile | 当前是 per-block(为了配合检查点包裹) |
| C4 | ctx 1024 → 2048 | Flash 后 O(S²) 不再主导,长上下文是否可行?注意 §7 的注意力项占比会翻倍 |

C1 值得强调:§6.1 证明了"不检查点就 OOM",但那是**在旧的 cross_entropy 和旧注意力下**测的。Flash 省了 12 GB、B3 可能再省十几 GB——**"必须全检查点"这个结论需要在新基线上重测**。这是复盘的常见陷阱:旧结论会随着别处的优化而失效。

> **这份清单已经执行完毕**,全部结果、通过/推翻的判据、以及推荐给 D/N=20 的最终配置,见
> 《[实战-训练优化实验记录](实战-训练优化实验记录.md)》。本节保留为"当时的计划",以便和实际结果对照
> ——其中 B5 被实测判据否决、A2 的推算被推翻、C1 的旧结论确实失效,都记在那份文档里。
>
> **两条与本节直接相关的实测结果:**
> - **C1**:上面那句"需要在新基线上重测"是对的,但重测的结果是**边界只挪了一档**——K=2 可行(+11.7%,代价显存 19→57 GB),K=4 和全关**仍然 OOM**。所以"必须检查点"依旧成立,失效的是"必须**每层**检查点"。最终**没有采纳** K=2:显存贴天花板,风险不值那 11.7%。
> - **C3**:这一行当时只写了一句"当前是 per-block",没给预期。实测 **root 作用域反而更好:+6.2% 且显存少 0.29 GB**,是那一轮唯一"又快又省"的改动,已进推荐配置。同时在新基线上重测了 compile 本身的价值:**1.6×**——所以 §6.4 那个 **3.73× 不能再引用**,它的"不 compile"对照组还带着旧 loss 实现和旧注意力。**换了基线,旧的加速比就作废。**

### 阶段 D:D/N = 20 的正式训练

优化实验收敛后再启动。**目标 D/N ≈ 20**:

| 方案 | N | D | D/N | 数据来源 | 预估时长(按当前 104k tok/s) |
|---|---|---|---|---|---|
| **D1(推荐)** | 1.53B | **30B** | 19.6 | FineWeb-Edu 100BT 取 30B | **~80 小时**(3.3 天) |
| D2(缩模型) | 0.5B | 10B | 20 | 现有数据 | ~9 小时 |

**D1 是正解**——保住 1.5B 的模型容量,把数据补到位。前置工作:

1. 下载 FineWeb-Edu `sample/100BT` 中约 30B token 的分片(现有 10BT 只够 1/3),磁盘约 60 GB(uint16)
2. 步数:30e9 / 262144 ≈ **114,000 步**(全局 batch 不变)
3. **重新调 lr schedule**:cosine_iters 必须跟着改到 114000,warmup 可保持 1000-2000
4. lr 峰值可考虑略降(2e-4 → 1.5e-4),训程拉长 3 倍后稳定性风险上升
5. 阶段 B/C 的加速直接缩短这 80 小时——**这就是先做优化实验的经济理由**:B+C 若能再提 20%,省下 16 小时,远超实验本身的耗时

预期收益:val loss 应从 2.575 降到 **2.2-2.35** 区间(按 Chinchilla 幂律外推,未验证);MMLU 有机会脱离随机到 27-30%,但**1.5B 规模下不要期待大幅超过 30%**。

> ⚠️ 关于 MMLU 的现实预期:即使 D/N 补到 20,1.5B 模型的 MMLU 也很难到 35%+。那个量级需要 7B 以上。**把 MMLU 当"是否脱离随机"的二值信号看,而不是当可持续优化的连续指标。** 判断训练质量,val loss 和 ppl 更灵敏可靠。

---

<a name="12"></a>
## 12. 可复现命令

### 关键文件

| 文件 | 作用 |
|---|---|
| `scripts/encode_fineweb.py` | parquet → uint16 `.bin` 流式编码 |
| `scripts/train_xl.py` | FSDP2 + 激活检查点 + 梯度累积 + DCP save/resume |
| `gpt2xl/model_xl.py` | A1 模型的 FlashAttention 版(**仅注意力一处不同**) |
| `scripts/check_model_xl_equiv.py` | 数值等价性对拍 |
| `scripts/export_xl_checkpoint.py` | DCP 分片 → 单文件 `checkpoint.pt` |
| `scripts/eval_base.py` | MMLU + perplexity 评测 |
| `scripts/measure_throughput.py` | 吞吐测量(取两条日志间的瞬时速率,见 §6.5) |

> A1 已 tag 的 `gpt2xl/model.py`、`optimizer.py`、`nn_utils.py` **未做改动**,全部原样复用。

> 本节的 `cs336_basics/` 在抽取到本仓库时统一改名为 `gpt2xl/`,文件内容未动。
> 当时用的吞吐扫描脚本 `sweep_throughput.sh` / `sweep_flash.sh` 未随抽取带过来,
> 其职责由 `scripts/measure_throughput.py` 承接(后者用瞬时速率,不受 §6.5 那个累计平均陷阱影响)。

### 训练

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 uv run torchrun --nproc_per_node=8 --master_port=29540 \
  scripts/train_xl.py --run-name xl-full \
  --train-data out/data/fineweb_train.bin --val-data out/data/fineweb_valid.bin \
  --vocab-size 32000 --context-length 1024 \
  --d-model 1600 --num-layers 48 --num-heads 25 --d-ff 4288 --tie-embeddings \
  --micro-batch 32 --grad-accum-steps 1 \
  --max-iters 38000 --warmup-iters 1000 --cosine-iters 38000 \
  --lr 2e-4 --min-lr 2e-5 --weight-decay 0.1 --grad-clip 1.0 \
  --eval-interval 1000 --checkpoint-interval 2000 \
  --compile --resume
```

### 导出与评测

```bash
uv run python scripts/export_xl_checkpoint.py --run-dir out/runs/xl-full

CUDA_VISIBLE_DEVICES=0 uv run python scripts/eval_base.py \
  --run-dir out/runs/xl-full --tokenizer-dir data/tokenizers/owt-32k \
  --mmlu-dir /path/to/mmlu \
  --val-data data/fineweb_valid.bin \
  --num-shots 0 --ppl-windows 2000
```

> 上面两条是当时的命令,路径按抽取后的仓库布局改过(`out/data/` → `data/`,
> `out/tokenizers/` → `data/tokenizers/`)。MMLU 数据不在本仓库,`--mmlu-dir` 填自己的路径;
> 省略该参数则只跑 perplexity。那次运行的评测结果已归档在
> `results/runs/xl-full/eval_base_{0,5}shot.json`。

### 产物位置

```
out/runs/xl-full/
├── config.json              # 完整超参
├── log.jsonl                # 1958 行:1900 train / 38 eval / 19 ckpt / 1 final
├── ckpt/                    # 18 GB DCP 分片(含优化器状态)
├── checkpoint.pt            # 5.9 GB 单文件(仅权重,供推理/评测)
├── eval_base_0shot.json     # MMLU 0-shot + ppl,含 57 学科明细
└── eval_base_5shot.json     # MMLU 5-shot
```

---

## 本次运行沉淀的五条经验

1. **排除法能定位瓶颈,但不能替代 profiler。** micro_batch 扫描排除了算术强度、OOM 测试排除了显存,剩下注意力——这条推理对了,但纯属瓶颈足够明显。§10.1 那个盲区就是代价。
2. **换实现之前先证明数值等价。** `logits Δ=9e-7 / loss Δ=0 / grad Δ=0` 这三个数,是敢把 26 小时押在新代码上的唯一依据。
3. **累计平均吞吐会系统性低估带预热成本的优化。** 差了 22%,差点把 compile 判成负优化。用相邻检查点算瞬时。
4. **报 MFU 必须说口径。** 同一次运行,6ND 是 38.4%、含注意力项 42.3%、HFU 51.2%。
5. **旧的显存结论会随别处的优化失效。** "必须全量激活检查点"是在旧注意力 + 旧 loss 下测的,Flash 已省 12 GB,这个结论现在需要重测(C1)。
