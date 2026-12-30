---
layout: post
title: "理解vLLM 06 GPU计算"
date: 2026-12-30 11:20:00 +0800
categories: vLLM
tags: [vllm]
---

<figure class="diagram-image" style="--diagram-max-width: 1120px;">
  <button class="diagram-image__trigger" type="button" aria-label="放大查看vLLM GPU计算流程图">
    <img src="{{ '/assets/images/vllm/06/vLLM_06.png' | relative_url }}" alt="vLLM GPU计算流程：CPU侧接收SchedulerOutput，维护请求槽位、暂存并应用块表更新、准备模型输入并选择计算图；GPU侧整理input_block_tables，在main_stream中完成H2D、输入准备、正向传播、采样和后处理，在output_copy_stream中等待采样并异步拷贝结果；结果经batch_queue回收到Engine Core主循环">
  </button>
</figure>

<section class="numbered-sections" markdown="1">

本篇介绍产生一轮调度列表`SchedulerOutput`后的GPU计算过程。聚焦于Qwen2.5-3B 单机单卡的场景，无投机解码，无LoRA，TP、PP、DP都为1，不要求结构化输出，使用AsyncScheduler，批队列深度 max_concurrent_batches=2，开启chunk prefill，使用 V2 Model Runner。

下面按照流程的先后顺序介绍。

# 处理SchedulerOutput中的已完成、新增、存量请求

拿到`SchedulerOutput`后，分别处理其中的已完成、新增、存量三部分请求。

### 已完成请求

对于已完成的请求（包括被抢占的请求），首先会将被抢占的请求集合加入到已完成请求的集合，然后将已完成请求挨个从`req_id_to_index`和`index_to_req_id`集合中清除。

关于`req_id_to_index`和`index_to_req_id`两个集合：

`index`也可称为槽位号。GPU侧的数据是预分配的定长数组，所有按请求存的内容都拿槽位号当下标，所以需要维持槽位号和请求id的映射关系。这些数组要整体搬上GPU，会被kernel按行读取，每一步如果重新分配的话会拉低性能。所以这些数组一次分配好，槽位号池固定，用时分配，完成时回收。

所以已完成和被抢占的请求，会将对应的槽位号从两个映射集合中清除，将槽位号归还到`free_indices`队列，以免槽位号耗尽。

### 新请求

新请求先从`free_indices`取到一个槽位号，然后在`req_id_to_index`和`index_to_req_id`两个集合中登记请求id和槽位号的映射关系。后续相关操作都用槽位号做索引。

记录请求的`max_seq_len`、`prompt_len`、`prefill_len`、`num_computed_tokens`：

- `max_seq_len`：等于`prompt_len + max_tokens`，是请求长度的上限

- `prompt_len`和`prefill_len`：`prompt_len`是用户输入提示词，`prefill_len`是送入模型的token数，通常等于`prompt_len`，而被抢占后恢复的请求会把已生成的部分输出token也算入。

- `num_computed_tokens`：已算进度，Scheduler篇有介绍。在CPU和显存中都有，先更新CPU侧，再写到暂存区等待择机发送到GPU。

记录新请求的KV块号：

- 新请求的KV块号存入暂存区，等待择机发往GPU。

- GPU运算部分，只在GPU中有完整块表，此处提交的是请求对应的信息，不写入CPU侧的块表。

记录请求对应的采样参数：

- 温度、top_p、top_k、min_p。

- 重复惩罚、频率惩罚、存在惩罚。

- token_id白名单、logit_bias。

- 禁用词。

登记以上信息后，将各种请求长度和采样参数提交到GPU，块表信息暂不提交，等待处理完存量请求后一起发送。

### 存量请求

存量请求只发送增量以减少通信开销：

- 更新已算进度`num_computed_tokens`。

- 如果有新的KV块，追加登记，存入暂存区，等待择机发往GPU。

- 记录prefill阶段算的进度`num_computed_prefill_tokens`。用于记录chunk prefill的进度，也用于判断是否还处于prefill阶段，如果到了decode阶段，该值等于prefill的长度。

- 如果缓存命中了一个还未写满的块的话，准备写时复制。还未写满的块有两个写入源，需要复制一份给当前请求。

当新请求和存量请求以上环节都处理完后，将新请求和存量请求对块表的更改发往GPU。

如果到这里发现不需要计算，就返回代表空的`empty_output`，跳过后续处理阶段。

# 前期准备

## 尝试寻找匹配的计算图

一次前向计算需要发射上百个kernel，而GPU的计算速度比传输速度快得多。如果让CPU挨个组织发送kernel的话，GPU大部分时间就处于等待状态。计算图是通过提前录制将前向计算中kernel、依赖关系、参数固定下来，每一步只换缓冲区中的数值，其他不变，一次性发送给GPU，从而提高性能的手段。

图分为两种，`FULL`和`PIECEWISE`。

- `FULL`是将整个前向计算都录成图，录制token数不同的档位。比如我们的场景中实际录了35个FULL图，最高档位256。如果批次里每个请求恰好算1个token，就在`FULL`图中找合适的档位，向上取整，不足的部分填充占位符。如果超出最高档位，就不使用计算图，每个kernel单独发射。在我们的场景中decode请求都是每次算1个token的，所以如果批次中都是decode请求就会尝试匹配`FULL`图。

- `PIECEWISE`是将除attention外的RMSNorm、RoPE、FFN等部分各自录成图。

  - attention 不录进图：图只能原样重放，录的时候就得把这一批处理多少个请求、每个请求这一段算几个 token、每个请求要读多长的历史 KV 都定死。attention 得按每个请求各自的 token 数分组、按各自的历史长度去读 KV，请求一多，组合就太多，如果适配所有组合录图的话，浪费太大，不如每步现发 kernel。

  - RMSNorm、RoPE、FFN 这些逐 token 的阶段只看这一批一共有多少个 token，按 token 数录几档就够。`FULL` 之所以能整张录，是因为它只用在全是 decode 请求的批次：每个请求恰好算 1 个 token，分组是固定的，只有请求数会变——按请求数录档、不足的部分填充占位符就行，图的数量和大小都控制得住。

  - 如果不符合 `FULL`图的条件，就会尝试匹配`PIECEWISE`图，也按照档位匹配，超过最高档位就不使用计算图，每个kernel单独发射。

- 如果不符合使用计算图的条件，就进入`eager`分支，每个kernel单独发射。录制时也走`eager`分支。

## prepare_inputs / prepare_attn

<figure class="diagram-image" style="--diagram-max-width: 1120px;">
  <button class="diagram-image__trigger" type="button" aria-label="放大查看prepare_inputs输入数组示意图">
    <img src="{{ '/assets/images/vllm/06/vLLM_06_b.png' | relative_url }}" alt="prepare_inputs输入数组示意：三个请求按batch_index拼接成input_ids，query_start_loc标记各请求起点，positions记录各token的位置，seq_lens记录序列总长度，logits_indices标记取logits的位置">
  </button>
</figure>

匹配计算图后，需要为计算做一些前期准备。调度结果是按请求组织的，而前向计算需要将本批次需计算的token拼成连续数组。

GPU缓冲都是定长的，对显存进行读写时往往需要通过数组地址+偏移量的方式定位内容，所以会有一些下标转换工作。

首先给本批次内的请求重新排序。decode请求排前边，其余请求中计算token数少的排前边，token数多的排后边。这样方便区分decode和prefill请求。请求排序后，各请求本轮计算token数、各请求对应的槽位号也按相同排序组织。

排序后将所有请求本次要处理的token放入`input_ids`，按序给请求分配`batch_index`，建立`batch_index`到槽位号的映射。`batch_index`是本批GPU运算时的索引。prefill的token是从输入得到的，decode拿的是GPU内的上一步采样出的token。

`input_ids`只存放了token，`query_start_loc`以token数累加和的形式存各请求起始位置，相当于定位用的偏移量。

`positions`存放`input_ids`中的每个token在原请求序列中的位置，供后续RoPE使用。

`seq_lens`存加上本批token后的请求序列总长度，attention按`seq_lens`决定读多长的KV。因为块表也是定长的，未用到的部分可能是脏数据，所以需要说明处理长度。

前向计算完后每个token都会产生hidden state，但采样只需要尾部token对应的hidden state，所以用`logits_indices`记录每个请求应该从哪个位置取。

然后将这些信息打包进`InputBatch`，供后续环节使用。

`InputBatch`准备好后，prepare_attn继续为前向计算准备块表和`slot_mapping`。

显存里有两张块表，第一个是完整的块表，按照槽位号的顺序存放请求的KV块号。而attention需要按批次顺序读取，从完整块表上只能读到槽位号顺序，所以需要按批次顺序整理一份仅包含本批请求的块表，作为第二个。按照刚才介绍的批次顺序组织，供前向计算使用。

显存中都是预先分配的定长区域，有效块号后面的是无关旧数据，读取时会按`seq_lens`截断以免读到脏数据。

接下来需要记录本批每个token计算后的KV写入哪里，用`slot_mapping`存放每个token计算后的KV写入位置。用`positions`的位置号除以块大小得到逻辑块号、取余得到块内偏移，再按请求的槽位号去完整的块表查这一格得物理块号，写入位置 = 物理块号 × 块大小 + 块内偏移。

`slot_mapping`也是定长的，有效内容之后的部分用-1填充，写KV时遇到-1就跳过。

最后这两张张量连同`query_start_loc`、`seq_lens`等一起组装成attention元数据，供前向计算使用：写KV按`slot_mapping`找位置，attention读历史KV按块表找物理块。

# 前向计算

前期准备做好后，就按匹配到的图计算。每层attention先按`slot_mapping`写入本步的KV，再按块表读历史KV算attention，整批算完，每个token得到一个hidden state。

- 如果批次内全是decode请求，就走FULL图，计算方式就是把计算图重放一次。

- 如果批次内还有prefill请求，就走PIECEWISE图，attention部分现组织计算，其余部分重放计算图。

- 如果token数超过录制好的计算图的最大档位，或者是第一次需要录制计算图，就走eager方式，全部现组织计算。

# 采样

前向计算结束时不会当场采样，而是把这次前向的状态（`InputBatch`、每个token的hidden state等）先暂存下来；紧接着的采样环节先把这些状态取出来，再把暂存清空，避免被重复消费。

采样第一步是从hidden state里取出要采样的那几行：按前面准备好的`logits_indices`，把每个请求尾部token的hidden state挑出来，过LMHead得到每个请求的logits。

如果请求要求结构化输出（输出必须符合固定格式，每一步只有部分token允许出现），调度器会提前把这一步的位图算好：整个词表每个token一个bit，0表示不允许。位图在CPU上，先异步拷到显存。而位图只包含要求结构化输出的请求，和logits的行对不上，所以还要建一张“位图第i行对应logits第几行”的映射一起拷上去；拷贝完成后发kernel，把位图里不允许的位置的logit写成-inf。

接下来logits交给采样器。先按请求依次应用logit bias、惩罚、禁用词、温度、min_p；top_k、top_p这两个参数单独取出来，因为后续两种采样方式对它们的用法不同。

之后选采样方式：默认用FlashInfer采样器；但只要出现以下任一情况就改用Gumbel采样。

- 没有任何请求用top_k/top_p。

- 有greedy请求（温度为0）。

- 有请求指定了种子。

- 需要给请求返回处理后的logprobs。

每个请求产出1个采样token，还在chunk prefill中间的请求除外，它的采样结果会被丢掉，因为prompt还没算完，不需要这一步的产出。结果先组装成`SamplerOutput`，这时它还是显存里的张量。

接着组装最终要交回引擎的`ModelRunnerOutput`（采样token先留空），并创建`AsyncOutput`：它负责发起异步回传，先让拷贝等前面的计算算完，再把采样出的token从显存拷回内存，记一个完成标记（event），不等拷贝完成就继续往下走。

然后在显存里做后处理：更新已算token数、记下刚采样出的token（下一步decode的输入）、把新token追加到完整token序列、序列总长度+1、更新惩罚统计。（后处理有意放在创建`AsyncOutput`之后，这样拷贝不用等后处理。）再返回`AsyncOutput`。

等真正要取结果时（Engine Core拿结果凭证来取，也就是`future.result()`），才通过`AsyncOutput.get_output()`同步等拷贝完成，把采样token填进`ModelRunnerOutput`，得到这一步计算结果。随后将结果交回Engine Core，由调度器安排下一轮任务。

</section>