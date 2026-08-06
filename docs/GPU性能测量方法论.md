# GPU 性能测量方法论:如何诚实地给深度学习模型"计时"

> 学习笔记 · 主题:**测量(Profiling & Benchmarking)**,不涉及优化。
>
> 系统优化有一条铁律:**先测量,再优化(measure first, optimize later)**。在你不知道时间和显存花在哪之前动手优化,大概率是在优化一个只占 2% 的东西——这叫"过早优化"。这篇笔记只讲清楚一件事:怎么把"测量"这件事做对、做可信。所有方法都是通用的,可迁移到任何 PyTorch / CUDA 训练与推理场景。

---

## 目录

1. [为什么"测量"本身是门学问](#1)
2. [坑一:GPU 是异步的,普通秒表会撒谎](#2)
3. [坑二:第一步是个"大骗子"——warmup](#3)
4. [坑三:测一次不算数——多次测量与报告方差](#4)
5. [把三个原则合成一个基准脚本](#5)
6. [从"测总量"到"测归属":nsys + NVTX](#6)
7. [算术强度:解释"为什么慢"的心智模型](#7)
8. [测量显存:峰值与随时间的曲线](#8)
9. [基准实验设计:控制变量与尺寸阶梯](#9)
10. [一个常见误区:测性能需要真的训练模型吗?](#10)
11. [速查清单](#11)

---

<a name="1"></a>
## 1. 为什么"测量"本身是门学问

给一段 CPU 代码计时很简单:记开始时间、跑、记结束时间、相减。但 GPU 深度学习代码有三个特性,让"天真的计时"给出的数字几乎全是错的:

- **异步执行**:Python 代码返回时,GPU 计算往往还没做完。
- **一次性开销**:首次运行要付大量"开业成本",让首步慢得离谱。
- **系统抖动**:单次测量可能撞上时钟波动、其他进程抢占。

下面三节分别拆解,并给出对应的规程。把这三条做对,你的数字才配叫"测量数据"。

---

<a name="2"></a>
## 2. 坑一:GPU 是异步的,普通秒表会撒谎

### 现象

当你在 Python 里写:

```python
t0 = time.perf_counter()
output = model(x)                 # 看起来在这里执行
dt = time.perf_counter() - t0     # 测出来接近 0 ??
```

测出来的时间可能只有零点几毫秒,远小于模型真实的计算时间。

### 原因

CPU 和 GPU 是**两条独立的流水线**。`model(x)` 这行代码做的事,只是把一系列 GPU 计算任务(CUDA kernel)**塞进一个队列(CUDA stream)**,然后 CPU 立刻返回继续往下走。GPU 在后台异步地、慢慢地执行队列里的任务。

所以上面测的其实是**"下单时间"**(CPU 把任务扔进队列有多快),而不是**"做菜时间"**(GPU 真正算完要多久)。

### 解法:显式同步

在停秒表之前,强制 CPU **等 GPU 把队列清空**:

```python
import torch, timeit

t0 = timeit.default_timer()
output = model(x)
torch.cuda.synchronize()          # ← 关键:阻塞 CPU,直到 GPU 全部完成
dt = timeit.default_timer() - t0  # 现在测的才是真实的墙钟(wall-clock)时间
```

`torch.cuda.synchronize()` 的语义是:"CPU 在这里等着,直到当前设备队列里的所有 kernel 执行完毕。"加上它,你量的才是端到端的真实耗时。

> **两种主流计时方式**
> - **`synchronize` + CPU 计时器**(本文用法):简单,测的是"CPU 下单 + GPU 执行"的端到端墙钟。对完整训练步足够,因为 CPU 下单开销相对可忽略。
> - **CUDA Event**(`torch.cuda.Event(enable_timing=True)`):在 GPU 时间线上打点,`start.record()` / `end.record()` 后 `end.elapsed_time(start)`,只测纯 GPU 时间、不含 CPU 开销。适合测单个 kernel 或极短操作。

---

<a name="3"></a>
## 3. 坑二:第一步是个"大骗子"——warmup

### 现象:同一段代码,第一次跑慢且不稳

下面是一组真实测量数据(medium 尺寸模型,完整训练步,固定测 10 步,只改变 warmup 步数):

| warmup 步数 | 均值 (ms) | 标准差 (ms) |
|---|---|---|
| **0** | 495.6 | **163.5** ← 方差爆炸 |
| 1 | 441.6 | 0.10 |
| 2 | 441.4 | 0.18 |
| 5 | 440.9 | 0.19 |

不做 warmup 时,均值被抬高约 **12%**,标准差从 0.1ms 暴涨到 **163ms**。这说明**首步是一个巨大的离群点**。

### 原因:一次性的"开业成本"

首次运行时要一次性支付一堆只付一次的开销:

- **CUDA context 创建**:GPU 运行时环境初始化。
- **cuBLAS / cuDNN autotuning**:库会试跑几种矩阵乘 / 卷积算法,挑最快的记下来,后续复用。
- **惰性显存分配**:PyTorch 的显存分配器第一次用到某尺寸才向驱动申请(`cudaMalloc`),之后从缓存池复用。
- **`torch.compile` / JIT 编译**:首次触发编译。

这些就像餐厅开业第一单要现找食材、熟悉流程,之后就快了。把首步算进平均,均值虚高、方差爆表。

### 解法:先空跑几步"热身",不计时

```python
# 热身:不计时,只为把一次性开销付掉
for _ in range(warmup_steps):
    one_step()
    torch.cuda.synchronize()      # 热身也要同步,确保开销真的付完了

# 正式计时
per_step = []
for _ in range(measure_steps):
    t0 = timeit.default_timer()
    one_step()
    torch.cuda.synchronize()
    per_step.append(timeit.default_timer() - t0)
```

### 该热身几步?

上表给出经验结论:**1 步 warmup 就能让方差从 164ms 掉到 0.1ms**,再加到 2/5 步几乎没差别——说明这些一次性开销一步就摊完了。

但实践中建议**默认留 3–5 步**更稳妥:一旦启用了 `torch.compile` 或 cuDNN benchmark 模式,定型可能需要好几轮迭代,1 步不够。

---

<a name="4"></a>
## 4. 坑三:测一次不算数——多次测量与报告方差

单次测量可能撞上系统抖动(GPU 时钟频率波动、别的进程抢占、后台 I/O)。**正确做法:测很多步,报告均值 + 标准差。**

```python
import statistics
result = {
    "mean_s": statistics.mean(per_step),
    "std_s":  statistics.pstdev(per_step),   # 标准差和均值一样重要
}
```

**为什么标准差和均值一样重要?** 因为它回答了"这个均值可不可信"。

- 若 std 很小(如上表 warmup≥1 时 <0.3%),说明测量稳定、均值可信。
- 若 std 很大(如 warmup=0 时 163ms),这个均值本身就不该被采信。

一句话:**会报方差,是"随便跑个数"和"做测量"之间的分水岭。** 报告任何性能数字,都应带上 `均值 ± 标准差` 和测量条件(warmup / steps / 精度 / 输入形状)。

---

<a name="5"></a>
## 5. 把三个原则合成一个基准脚本

三条原则(同步、热身、多测报方差)合起来,就是一个通用的计时骨架。下面是一个精简、可复用的模板:

```python
import contextlib, statistics, timeit
import torch

def benchmark(one_step, *, warmup=5, steps=10, device="cuda"):
    """通用 GPU 计时器。one_step 是一个无参函数,执行"要测量的一步"。"""
    def sync():
        if "cuda" in device:
            torch.cuda.synchronize()

    # 1) 热身(不计时)
    for _ in range(warmup):
        one_step(); sync()

    # 2) 正式计时
    per_step = []
    for _ in range(steps):
        t0 = timeit.default_timer()
        one_step()
        sync()                               # 停表前同步
        per_step.append(timeit.default_timer() - t0)

    return {
        "mean_ms": statistics.mean(per_step) * 1e3,
        "std_ms":  statistics.pstdev(per_step) * 1e3 if steps > 1 else 0.0,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1024**3 if "cuda" in device else None,
    }
```

### 把"要测的一步"参数化

一个好的基准脚本会把**"测什么"**做成开关,这样同一份代码能服务所有测量场景。对训练而言,通常分三档:

```python
def make_one_step(model, x, y, mode, optimizer=None, autocast=None):
    autocast = autocast or contextlib.nullcontext()
    def one_step():
        with autocast:
            logits = model(x)
            if mode == "forward":            # ① 仅前向(推理时延)
                return
            loss = loss_fn(logits, y)
        loss.backward()                      # ② 前向 + 反向
        if mode == "full":                   # ③ 完整训练步(+ 优化器)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return one_step
```

三档的意义:

- `forward` —— 推理时延。
- `forward_backward` —— 训练的计算主体。经验上约为纯前向的 **2×**(反向要算激活梯度和参数梯度,约两倍前向计算量)。
- `full` —— 再加优化器步。经验上比 `forward_backward` 再多 **~10%**(优化器状态更新)。

一组真实数据(fp32,固定输入形状,5 warmup + 10 measured):

| 模型尺寸 | forward | forward+backward | full(含优化器) |
|---|---|---|---|
| small | 43.9±0.2 | 134.0±0.1 | 146.7±0.3 |
| medium | 132.2±0.1 | 404.4±0.1 | 441.2±0.3 |
| large | 274.9±0.1 | 865.5±7.4 | 948.2±0.2 |

可以清楚看到 `反向 ≈ 2× 前向`、`优化器 ≈ +10%` 的规律,且标准差普遍 <0.3%(测量可信)。

> **一个易忽略的显存卫生细节**:测峰值显存前要先 `torch.cuda.reset_peak_memory_stats()`,否则会把 warmup 阶段的历史峰值算进来。

---

<a name="6"></a>
## 6. 从"测总量"到"测归属":nsys + NVTX

前面的脚本告诉你"一步 440ms"。但这就像体检只测了个总体重——知道胖了,不知道胖在哪。**要优化,先得知道时间花在哪个 kernel 上。**

### 工具:nsys(Nsight Systems)= 示波器

`nsys` 能记录 GPU 时间线上**每个 kernel 何时开始、跑多久、调用几次**。原始输出类似:

```
ampere_sgemm_128x64_tn   47.8%   (被调用数百次)   ← 矩阵乘
elementwise_kernel        ...                       ← 逐元素(激活/缩放/加法)
vectorized_softmax        ...                       ← softmax 归约
```

### 问题:nsys 只认识 kernel 名,不认识你的代码

nsys 看到的是一堆底层 CUDA kernel,但**不知道每个 kernel 属于你代码的哪一部分**:这个 `sgemm` 是前向还是反向?是注意力里的还是 FFN 里的?就像 CT 片上一片白影,不知对应哪个器官。

### 解法:NVTX = 贴在代码上的"探针标签"

**NVTX(NVIDIA Tools Extension)** 让你在自己的代码里打**时间戳区间标签**。nsys 抓取时会把标签和底层 kernel 对齐,于是你能问:"`forward` 这个标签区间里,都跑了哪些 kernel、各占多久?"

**粗粒度——阶段级标签:**

```python
import torch.cuda.nvtx as nvtx

def one_step():
    with nvtx.range("forward"):
        logits = model(x); loss = loss_fn(logits, y)
    with nvtx.range("backward"):
        loss.backward()
    with nvtx.range("optimizer"):
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
```

**细粒度——模块内部标签**(以自注意力为例,把三个子步骤分别包起来):

```python
@nvtx.range("scaled dot product attention")
def annotated_attention(Q, K, V, mask=None):
    d_k = K.shape[-1]
    with nvtx.range("computing attention scores"):
        scores = einsum(Q, K, "... q d, ... k d -> ... q k") / math.sqrt(d_k)
        if mask is not None:
            scores = torch.where(mask, scores, float("-inf"))
    with nvtx.range("computing softmax"):
        weights = softmax(scores, dim=-1)
    with nvtx.range("final matmul"):
        out = einsum(weights, V, "... q k, ... k d -> ... q d")
    return out
```

一个实用技巧:用 **monkeypatch** 热替换原实现,免改被测代码的源码:

```python
import my_model
my_model.scaled_dot_product_attention = annotated_attention   # 数值不变,只多了标签
```

### 运行 nsys

```bash
nsys profile --trace=cuda,nvtx --output=report \
    python -m your_benchmark --nvtx --warmup 2 --steps 3
```

要点:

- `--trace=cuda,nvtx`:同时抓 CUDA kernel **和** NVTX 标签,两者才能对齐。
- **步数很少(如 3 步)**:nsys 剖析本身有开销、会拖慢运行;而且它抓的是"每个 kernel 的归属"(结构信息),不是求稳定的平均时延,所以少跑几步足够看清结构。
- NVTX 区间应设计成**平时零开销**(用一个开关,非剖析模式下退化为 `contextlib.nullcontext()`),只在剖析时启用。

### 一个真实结论(测归属的价值)

用上面的细粒度标签剖析自注意力(medium 尺寸,序列长 1024),得到各子步骤的 GPU 时间:

| 子步骤 | GPU 时间 | 本质 |
|---|---|---|
| scores matmul(QKᵀ) | 199 ms | 计算受限 |
| final matmul(权重×V) | 119 ms | 计算受限 |
| **softmax** | **189 ms** | **访存受限** |

关键洞察:按浮点运算量(FLOPs)算,两个 matmul 的计算量约是 softmax 的几十倍(差一个 `d_head` 因子),但**运行时之比只有 ~1.7 倍**。softmax **严重"超时"于它应得的时间份额**。

这个"归属"级别的发现,是纯计时(只知道总时间)永远给不出的——而它恰恰指出了该优化的方向。下一节解释这个现象背后的通用心智模型。

---

<a name="7"></a>
## 7. 算术强度:解释"为什么慢"的心智模型

上一节的 softmax 现象,用**算术强度(Arithmetic Intensity)** 就能解释。这是理解一切 GPU 性能问题的核心概念。

> **算术强度 = 计算量 / 访存量 = FLOPs / Bytes**
> 即"每从显存读写一个字节,能做多少次浮点运算"。

据此,GPU 上的算子分两类:

- **计算受限(compute-bound)**:算术强度高。数据读进来能反复参与很多次乘加,计算单元(如 Tensor Core)吃得饱。瓶颈是算力。**矩阵乘是典型**——一块数据参与大量乘加。
- **访存受限(memory-bound)**:算术强度低。读一次数据只做一两次运算,大部分时间在**等数据从显存搬进搬出**。瓶颈是显存带宽。**逐元素算子、归约(softmax、LayerNorm、加法、激活函数)是典型**。

回看 softmax:它对一个 S×S 的矩阵,每个元素只做个 exp、加一下,而且为了求 max、求和、再归一化,要**把整个大矩阵读写好几遍**。计算极少、访存极多 → 访存受限 → 运行时远超其 FLOPs 占比。

**这个模型的实用价值**:当你测出某个算子"超时"(运行时占比 ≫ FLOPs 占比),基本可以断定它是访存受限的,优化方向是**减少访存**(算子融合、分块避免物化大中间张量、提高数据复用),而不是堆算力。反之,计算受限的算子(如大矩阵乘)通常已被 cuBLAS 高度优化,能压榨的空间小。

> **Roofline 模型**是这套思路的图形化:横轴算术强度、纵轴可达吞吐,一条"屋顶线"由显存带宽的斜坡段和算力的水平段构成。算子落在斜坡段=访存受限,落在水平段=计算受限。测量的目标之一就是定位你的热点算子落在屋顶线的哪一段。

---

<a name="8"></a>
## 8. 测量显存:峰值与随时间的曲线

时间之外,显存是另一个要测的维度(尤其是它决定了"能不能跑起来")。两个层次:

### 峰值显存(一个标量)

```python
torch.cuda.reset_peak_memory_stats()     # 测量前清零
run_one_step()
peak_gb = torch.cuda.max_memory_allocated() / 1024**3
```

用它回答"这个配置会不会 OOM"。一组真实数据(同一大模型,只改上下文长度,完整训练步 vs 纯推理):

| 上下文长度 | 前向(推理) | 完整训练步 |
|---|---|---|
| 128 | 12.91 GB | 51.42 GB |
| 2048 | 21.30 GB | **OOM(>80GB)** |

推理和训练的巨大差距,来自训练要**保存前向的中间激活**供反向使用——这引出下一个层次。

### 显存随时间的曲线(一条时间线)

峰值只是一个点,更有信息量的是显存**随时间怎么变**。PyTorch 能录制完整的分配历史:

```python
torch.cuda.memory._record_memory_history(max_entries=1_000_000)   # 开始录
run_one_step()
torch.cuda.memory._dump_snapshot("mem.pickle")                    # 存快照
torch.cuda.memory._record_memory_history(enabled=None)            # 停止
```

把 `mem.pickle` 拖进 [pytorch.org/memory_viz](https://pytorch.org/memory_viz) 可看到 **Active Memory Timeline**。典型形态:

- **纯推理(`no_grad`)**:锯齿状小幅波动、无持续累积——中间张量用完即释放,不保存反向激活。
- **完整训练步**:前向阶段**阶梯式单调上升**(每层激活被留存供反向),在**反向开始处达到峰值**,随反向逐层释放激活而回落,最后优化器步再有一小段。

从这条曲线能一眼判断"当前处于哪个阶段"、"峰值出现在何处"、"哪些张量占大头"——这是单个峰值标量给不出的诊断力。

---

<a name="9"></a>
## 9. 基准实验设计:控制变量与尺寸阶梯

会计时之后,还要会**设计实验**,否则测出一堆孤立数字,看不出规律。两个原则:

### 控制变量法

一次只让**一个变量**变动,其余全部钉死。例如比较不同模型尺寸的时延,就固定 `batch / 上下文长度 / 词表 / 精度 / warmup / steps`,只改尺寸。这样测出的差异才能干净地归因到"尺寸"上。报告里应显式声明"共享默认配置",让结果可复现、可比较。

### 尺寸阶梯:让"趋势"显形

不要只测一个点。把变量排成一个**逐级放大的阶梯**(如 small→medium→large→xl),趋势才会浮现。单测一个点你只知道"它要 440ms",测一个阶梯你才能得出诸如:

- 时延随规模如何增长;
- 某优化的收益随规模增大还是减小(如低精度加速比随模型增大而增大);
- 在哪个规模会撞上显存墙(OOM)。

**这些"关于趋势的结论",单个数据点根本给不出。** 阶梯化 + 控制变量,是把"性能 vs 规模"从孤点变成可观测曲线的方法。

同理,序列长度、batch 大小、精度(fp32/bf16)都可以各自做成阶梯,交叉扫描(sweep),用脚本自动化跑完存成结构化数据(如 JSONL),再统一制表。

---

<a name="10"></a>
## 10. 一个常见误区:测性能需要真的训练模型吗?

**不需要。** 这是理解 benchmark 最重要的一点。

性能测量(时间 / 显存)可以用**随机初始化的权重 + 随机生成的输入**:

```python
torch.manual_seed(0)                                   # 固定种子,保证可复现
model = build_model(config)                            # 随机初始化,未经训练
x = torch.randint(0, vocab_size, (batch, seq_len))     # 随机 token
y = torch.randint(0, vocab_size, (batch, seq_len))     # 随机 target
```

原因:**一步的耗时和显存,只取决于计算图的形状(张量维度、算子种类),与张量里的数值无关。**

- 一次前向要做多少次矩阵乘、每个矩阵多大 → 完全由 `batch / seq_len / 宽度 / 层数` 决定,与权重是"训练好的"还是"随机的"无关。
- 显存占用 → 由张量形状决定,与数值无关。
- GPU 做一次 matmul 的耗时 → 只看形状和 dtype,不看内容。

所以**训练好的模型和随机模型,跑一步的时间与显存完全相同**。训练只改变权重的**数值**(让 loss 下降),不改变**计算的形状**。这带来巨大好处:训练一个大模型要数天,而 benchmark 一步只要几百毫秒——跑 warmup + 10 步几秒钟就能测完一个配置。

> **注意**:即便不为了"学习",`full` 模式里仍然要真的执行 `loss.backward()` 和 `optimizer.step()`——不是为了训练,而是为了**让计算图里真的发生反向和优化器更新**,这样才能测出它们的时间和显存开销。测的是"训练一步这个动作的成本",而不是"训练"。
>
> **唯一的例外**:当测量目标与数值本身相关时(如测收敛速度、复现某个数值不稳定的 bug),才需要真实权重和真实数据。纯性能/显存测量不需要。

---

<a name="11"></a>
## 11. 速查清单

给任何 GPU 代码做性能测量时,逐条自查:

**计时正确性**
- [ ] 停秒表前调用了 `torch.cuda.synchronize()`(或用 CUDA Event)?
- [ ] 正式计时前跑了 warmup(建议 3–5 步)?
- [ ] 测了多步(如 10 步),报告了 `均值 ± 标准差`?
- [ ] 标准差足够小(如 <1%),证明均值可信?

**显存**
- [ ] 测峰值前调用了 `reset_peak_memory_stats()`?
- [ ] 需要诊断分配模式时,录了 memory snapshot 看时间线?

**归属定位**
- [ ] 只测总时间不够时,用 nsys + NVTX 标签定位到具体 kernel / 阶段?
- [ ] 用算术强度判断热点是计算受限还是访存受限,从而选对优化方向?

**实验设计**
- [ ] 控制变量,一次只动一个?
- [ ] 声明了共享默认配置,结果可复现?
- [ ] 做成尺寸/长度阶梯,让趋势而非孤点显形?
- [ ] 明确了是否需要真实数据(纯性能测量用随机数据即可)?

**报告**
- [ ] 每个数字都附带测量条件(精度、形状、warmup/steps、硬件)?

---

### 一句话总结

> **GPU 性能测量 = 诚实的秒表(synchronize + warmup + mean±std)+ 示波器(nsys + NVTX 定位归属)+ 显存时间线(memory snapshot)。** 三者合起来,再配上控制变量的实验设计,你才拥有"看清系统在哪慢、在哪撑"的完整工具箱——这是一切优化的前提。测量做不对,后面所有优化都是在流沙上盖楼。
