# Random Signal Probe 实验报告

## 一、实验信息

- Wandb Project: `ao-gpt-signal-probe`
- Wandb Run: `wikitext103-random-b64-signal-probe`
- 配置文件: [random.py](/home/admin/ych/aogpt_signal_probe/config/WikiText103/random.py)
- 输出目录: [out-wikitext103-random-signal-probe-b64](/home/admin/ych/aogpt_signal_probe/out-wikitext103-random-signal-probe-b64)
- Probe 结果目录: [signal_probe](/home/admin/ych/aogpt_signal_probe/out-wikitext103-random-signal-probe-b64/signal_probe)
- Wandb 链接: `https://wandb.ai/chenheyang15/ao-gpt-signal-probe/runs/4fktoi6y`

## 二、实验设置

本次实验使用 Random AO-GPT 在 WikiText103 上训练，主要配置如下：

- `block_size = 64`
- `batch_size = 64`
- `gradient_accumulation_steps = 2`
- `max_iters = 20000`
- `aogpt_train_mode = 'Random'`
- `main_eval_mode = 'Random'`
- `generalization_eval_mode = 'AR'`
- `signal_probe = True`
- `signal_probe_num_batches = 8`

本次 probe 的计算方式是：

1. 对每条 sampled chain，在 generation-step 空间中计算  
   `future_sum_after_step[t] = sum(loss_per_step[t+1:])`
2. 用 `order[t]` 把该值映射回 original position
3. 聚合得到每个 original position 的：
   - `avg_future_sum_after_appearance`
   - `avg_rank`
   - `top1_freq`
4. 用 `middle_avg_rank - edge_avg_rank` 追踪 middle 与 edge 的相对偏好

其中：

- `rank` 越低越好
- `middle_minus_edge_avg_rank < 0` 表示 middle 优于 edge

## 三、训练是否正常

训练过程整体正常，loss 稳定下降，并在 `step 20000` 正常结束。

关键 checkpoint 如下：

| Step | Val Loss | AR Generalization Val Loss |
| --- | ---: | ---: |
| 0 | 10.8707 | 10.8816 |
| 250 | 7.4427 | 7.4427 |
| 1000 | 7.2006 | 7.1948 |
| 19500 | 4.6371 | 4.6369 |
| 19750 | 4.6341 | 4.6338 |
| 20000 | 4.6248 | 4.6241 |

整体上：

- `val loss` 从 `10.8707` 降到 `4.6248`
- `mean_future_sum_after_appearance` 从 `342.34` 降到 `122.59`
- 总体 future burden 下降了约 `219.75`

这说明模型训练是成功的，probe 也确实记录到了“后续总负担下降”的过程。

## 四、Probe 总体结论

这次一共得到 `81` 个 probe snapshot，从 `step 0` 到 `step 20000`。

对最核心的 group 指标 `middle_minus_edge_avg_rank`，统计如下：

- 负值次数：`42`
- 正值次数：`39`
- 平均值：`-0.0121`
- 标准差：`0.2175`
- 最小值：`-0.5032`
- 最大值：`+0.4452`

这组数字其实已经很说明问题：

- 平均值非常接近 0
- 正负出现次数几乎对半
- 波动幅度明显大于平均偏移

所以如果直接回答“有没有很强、很稳定的 middle 优势”，答案应该是：

**没有。**

更准确地说：

- 有一些时刻会出现 middle 优于 edge
- 但这个现象并不稳定
- 从整体统计上看，信号很弱，区分度不高

## 五、关键时间点结果

| Step | Mean Future Sum | Middle Avg Rank | Edge Avg Rank | Middle - Edge |
| --- | ---: | ---: | ---: | ---: |
| 0 | 342.34 | 32.5988 | 32.4012 | +0.1976 |
| 250 | 235.11 | 32.3521 | 32.6479 | -0.2959 |
| 1000 | 225.85 | 32.4709 | 32.5291 | -0.0581 |
| 2000 | 195.56 | 32.5260 | 32.4740 | +0.0520 |
| 4000 | 154.32 | 32.2645 | 32.7355 | -0.4711 |
| 6000 | 141.66 | 32.4371 | 32.5629 | -0.1259 |
| 8000 | 138.60 | 32.5650 | 32.4350 | +0.1300 |
| 10000 | 133.93 | 32.4760 | 32.5240 | -0.0499 |
| 15000 | 125.32 | 32.4863 | 32.5137 | -0.0273 |
| 20000 | 122.59 | 32.2484 | 32.7516 | -0.5032 |

可以看到：

- `mean_future_sum` 一直在下降，这部分信号是明确的
- 但 `middle - edge` 在正负之间来回摆动
- 即使到后期，也不是单调地越来越负

因此更合理的判断不是“middle 偏好正在稳定形成”，而是：

**middle/edge 的差异很弱，并且混杂在较大的统计噪声里。**

## 六、final checkpoint 的位置结构

最终 checkpoint，也就是 `step 20000`，四个粗粒度区域如下：

| 区域 | 位置范围 | Avg Rank | Avg Future Sum |
| --- | --- | ---: | ---: |
| Left Edge | `0-15` | 32.7007 | 123.6133 |
| Left Middle | `16-31` | 32.3634 | 121.9920 |
| Right Middle | `32-47` | 32.1334 | 121.0093 |
| Right Edge | `48-63` | 32.8025 | 123.7438 |

如果只看 final checkpoint，它确实呈现出一个还算可解释的形状：

- 两侧 edge 都比中间差一些
- `right-middle` 是最好的区域
- `right-edge` 是最差的区域

但这里要非常小心：

- 这只是 final snapshot 的形状
- 不能代表整个训练过程中都存在同样清晰的结构
- 从时间序列角度看，这种结构并不稳定

所以 final checkpoint 可以说“有一点 middle-like pattern”，
但不能进一步夸大成“模型学出了稳定明确的 middle-first policy”。

## 七、top1_freq 的解读

`top1_freq` 在这次实验里非常分散，没有出现稳定的单一赢家位置。

例如：

- `step 0` 最常成为 top1 的位置是 `47`，频率 `0.0293`
- `step 250` 是 `38`，频率 `0.0332`
- `step 20000` 是 `3`，频率 `0.0293`

这说明：

- 没有某个固定位置一直最优
- `top1_freq` 的噪声很大
- 对这个实验来说，`top1_freq` 更适合作为辅助图，而不适合作为主结论依据

## 八、对“信号强不强”的直接判断

你的直觉基本是对的：

**这次实验没有出现特别好的、特别清晰的 signal。**

更具体地说，当前结果给人的感觉就是：

1. 所有位置的差异都不算大  
   `avg_rank` 大多都围绕中间值附近轻微波动，没有拉开明显层次。

2. `top1_freq` 区分度很低  
   不同位置的 top1 频率都很接近，没有明显尖峰。

3. `future_sum` 虽然整体下降，但 position 间差异不稳定  
   它更能反映“模型变好了”，不太能强有力地区分“哪个位置特别值得更早出现”。

4. `middle_minus_edge_avg_rank` 的时间曲线不够有说服力  
   它没有形成干净、持续、单调的偏移。

所以如果用一句比较直接的话总结：

**这次 Random + block_size=64 的 signal probe，只能说明“可能存在弱位置偏好”，但不足以支撑一个强结论。**

## 九、为什么会这样

我觉得至少有三个合理原因。

### 1. Random 训练目标本身很对称

在 Random mode 下，每个 position 都会经常被放到不同的 step 上。

这会带来两个结果：

- 模型确实会学到一些“谁对后续更有帮助”的统计结构
- 但这种结构不容易收缩成一个非常尖锐的固定位置偏好

也就是说，Random 目标天然就更容易得到“弱而分散的信号”，而不是“强而集中的信号”。

### 2. `block_size=64` 可能太短

序列较短时：

- middle 和 edge 的结构差异本身就会缩小
- 位置之间的“长期 downstream influence”更难被拉开

因此你现在看到的现象，很可能 partly 是因为 `64` 太短，导致可分性不足。

### 3. 当前 probe 采样量还不算大

目前每次 eval 只用 `signal_probe_num_batches = 8`。

虽然已经够做初步分析，但对于这种差异很小的信号来说：

- 方差仍然偏大
- `middle_minus_edge_avg_rank` 很容易抖动
- `top1_freq` 尤其容易不稳定

## 十、当前最稳妥的结论

如果现在就写一句论文式、比较诚实的结论，我会建议这样表述：

> 在 Random AO-GPT、WikiText103、block size 为 64 的设置下，signal propagation proxy 未呈现出强且稳定的 original-position 可分性。虽然 final checkpoint 中可观察到轻微的 middle 优势，但从整个训练过程来看，该信号整体较弱、波动较大，尚不足以支持明确的 position-priority 结论。

## 十一、建议下一步怎么做

如果目标是得到更清晰的 position 信号，我建议优先做下面几件事：

1. 把 `block_size` 拉回 `128`
   - 更长的序列更可能拉开 middle 和 edge 的差异

2. 把 `signal_probe_num_batches` 从 `8` 提高到 `16` 或 `32`
   - 先降方差，再看 signal 到底是不是被噪声盖住了

3. 跑 `random_permute` 做对照
   - 看看当前看到的弱信号，到底是来自 original position 本身，还是来自其他训练对称性

4. 如果后面你愿意，再补一个 `future_mean_after_appearance`
   - 用来区分“总 downstream burden”下降
   - 和“单位未来 step 难度”下降

当前最推荐的下一组对照是：

- `Random, block_size=128, signal_probe_num_batches=16`
- `Random_permute, block_size=128, signal_probe_num_batches=16`

这样最有机会回答：  
到底是 probe 太 noisy，还是 Random 本身就没有明显的 original-position preference。

