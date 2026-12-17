---
layout: post
title: "理解vLLM 04 Scheduler"
date: 2026-12-17 16:01:00 +0800
categories: vLLM
tags: [vllm]
---

<figure class="diagram-image" style="--diagram-max-width: 1120px;">
  <button class="diagram-image__trigger" type="button" aria-label="放大查看vLLM Scheduler一轮调度流程图">
    <img src="{{ '/assets/images/vllm/04/vLLM_04_a.png' | relative_url }}" alt="vLLM Scheduler一轮调度流程图">
  </button>
</figure>

本篇介绍Scheduler的工作流程，聚焦于Qwen2.5-3B 单机单卡的场景，无投机解码，无LoRA，TP PP DP都为1，不要求结构化输出，使用AsyncScheduler，批队列深度 max_concurrent_batches=2，开chunk prefill，使用 V2 Model Runner。

Scheduler的核心是把计算抽象成了追赶问题，从已算进度追赶到已知长度，在此基础上再进一步看如何分配资源。每个调度步中，Scheduler决定哪些`waiting`和`running`请求将要被调度，每个请求分别算多少，产出调度清单，用于后续执行。

下面将按照运行的先后顺序介绍。

<section class="numbered-sections" markdown="1">

# 初始化

在引擎进程运行的过程中，会一直维持3个队列：`running`、`waiting`、`skipped_waiting`。从`input_queue`中收到的请求会放进`waiting`队列里，`waiting`队列中的请求被调度选中开始处理时会转移到`running`队列里。完成处理的请求会从`running`队列中清理。`skipped_waiting`队列本场景中没用到，省略。

每一轮调度都会新建4个队列：`scheduled_new_reqs`、`scheduled_running_reqs`、`preempted_reqs`、`scheduled_resumed_reqs`。之所以还要再建队列，是因为这些队列的内容会作为这一步调度的结果之一返回，和`running`、`waiting`队列属于不同维度。

- `scheduled_new_reqs` 存本轮调度的，之前没运行过的新请求。

- `scheduled_running_reqs` 存本轮调度的，之前运行过没运行完的请求。

- `preempted_reqs` 存本轮被抢占的请求，如果KV Block无法满足所有`running`请求运行，有些请求可能被抢占，释放KV Block。还用于阻止本轮继续接纳 waiting 请求。被抢占请求的 ID 会进入`reset_preempted_req_ids`，随 `SchedulerOutput`返回。

- `scheduled_resumed_reqs` 存本轮恢复调度的，之前被抢占的请求。组装输出时会并入`scheduled_new_reqs`中。

在队列以外，每一轮进入schedule都会使调度步计数+1，并初始化本轮预算`token_budget`。

# 处理running请求

## 追赶问题

<figure class="diagram-image" style="--diagram-max-width: 896px;">
  <button class="diagram-image__trigger" type="button" aria-label="放大查看Scheduler追赶问题示意图">
    <img src="{{ '/assets/images/vllm/04/vLLM_04_b.png' | relative_url }}" alt="Scheduler追赶问题示意：请求A从初始状态经过一轮prefill和一轮decode推进计算进度，并伴随块表扩展；请求结束后退出running队列并释放KV">
  </button>
</figure>

vLLM把计算抽象成了追赶问题，从已算进度追赶到已知长度，不区分prefill、chunk prefill和decode。

以上图为例，一开始只有输入token，已算进度是0，已知长度是4，需要算4个token。这里的计算可以简化为计算KV。

经过一轮prefill后，4个token的对应KV算出来了，根据这些KV也采样出了第5个token。此时已算进度是4，已知长度是5。

再经过一轮decode后，第5个token的KV算出来了，根据KV采样出了第6个token。此时满足停止条件，请求结束，释放KV，不再调度。

可以看出，追赶实际上是下一步要计算的是已经确定、但尚未计算 KV 的 token：prefill 阶段是尚未处理的 prompt token；prefill 完成和每轮 decode 后，则是刚采样出的输出 token。

## 批队列深度

因为我们使用`AsyncScheduler`进行异步调度，所以计算追赶问题时需要计算占位token。

使用异步调度，是为了减少GPU等待，提高GPU利用率。如果同时只有一批任务，那么调度结果产出后，GPU才能计算，计算完再等待下次调度结果。同时有2批任务的话，可以在GPU计算第一批的同时，CPU进行第二批调度，充分利用GPU算力。

当开启批队列深度时，可能一个请求同时处于两批任务中。vLLM采用的是先发新任务，再收旧任务的方式。在第一批任务返回前，第二批任务调度时需要考虑到第一批任务可能的产出，计算追赶问题时会给第一批的产出预留出空间，用占位token代替。计算时，`待算长度 = 已知长度 + 占位长度 - 已算长度`。

## 处理running请求的流程

vLLM优先处理正在运行的请求，尽量满足正在运行的请求所需的资源，让正在运行的请求完成后释放资源。假如优先处理新请求，就可能出现每个请求都持有资源，但剩余资源不够任何请求完成的情况，互相卡住。

只要还有`token_budget`，而且`running`队列还有请求，就一直处理。直到遍历完`running`队列，或者`token_budget`用尽。

首先，检查每个请求输出token数量限制，如果加上占位token达到了输出token数量上限，就跳过处理该请求。

其次，计算追赶问题，这一步需要计算几个token。算出来待计算token数后，还需要看是否超过了`token_budget`的上限，以及是否超过了单条请求输入加输出的上限，如果触发上限的话，需要截断本轮调度数量。（开启chunk prefill后，prefill可以被切断，具体取决于这一步的`token_budget`是否足够处理整个prefill，不够的话就切断）如果待计算token数为0，就跳过这个请求。

然后根据待计算token数申请KV块（具体流程参考vLLM 03篇 PagedAttention）。如果申请失败，说明没有足够的KV块，就需要抢占其他请求，释放其他请求对应的KV块用于本请求继续。

如果最终申请到足够的KV块后，将请求添加进`scheduled_running_reqs`，记录本轮新增的KV块（因为之前运行计算出的KV块已保存，只记增量），记录待计算的token数量，扣除相应`token_budget`，处理下标前进1。依次处理直到条件不满足退出。

## 抢占请求

当处理`running`请求遇到KV块不足时，会抢占其他的`running`请求，将有限的显存凑一凑，先提供给一部分请求使之能继续计算直到完成，之后释放持有的KV块。

vLLM有两种调度策略：优先级和FCFS。抢占时需要考虑当前处于哪种调度策略。如果是优先级策略，就抢占优先级最低的任务中最晚到达的任务。如果是FCFS，就抢占running队列最后一个任务。

抢占后释放对应请求持有的KV块。将被抢占的请求添加到`preempted_reqs`队列中，也添加到`reset_preempted_req_ids`集合（用于worker清理被抢占请求的状态），将被抢占请求的状态改成`PREEMPTED`，将已算token数清零，输出占位清零，请求放回`waiting`队列头部。

然后重新申请KV块，如果不够的话继续抢占，直到申请成功。如果抢占到自己就结束running请求的处理流程（说明该请求是最应被抢占的，本轮无法调度）。

# 处理waiting请求

如果本轮被抢占队列`preempted_reqs`为空，`token_budget`还有余量，而且`waiting`或`skipped_waiting`队列中还有请求，就一直处理。直到`token_budget`用尽，或者`waiting`、`skipped_waiting`队列清空。

首先，检查正在运行的请求数是否达到了运行数上限，达到上限的话，不再处理请求。

其次，选择先处理哪个队列，如果调度策略是FCFS，先处理`skipped_waiting`，再处理`waiting`。如果调度策略是优先级，且两个队列都有请求，就根据哪个队列头部的请求优先级更高选择队列。

然后接手处理新请求，先查是否有对应的前缀缓存，如果有的话拿到命中的KV块数和对应的命中token数。

接着计算追赶问题，这一步需要计算几个token。算出来待计算token数后，还需要看是否超过了`token_budget`的上限，如果触发上限的话，需要切去超出的部分。

之后申请KV块，如果申请失败就退出处理waiting请求的环节。

申请KV块后，从等待队列中出队，追加到`running`队列。按请求原来的状态，是新请求还是被抢占后恢复调度的请求，放入本轮的`scheduled_new_reqs`或`scheduled_resumed_reqs`队列。

然后记账。记录本轮要调度的请求对应的KV块，包含缓存命中和本轮新分配的。记录要调度的token数。扣除相应`token_budget`。将请求状态改成`RUNNING`。将已计算token数设为缓存命中的token数，命中部分直接复用已有KV，不用再算。

接着调度下一个请求，直到条件不满足退出。

# 收尾与输出

这一步要调度的running请求和waiting请求都安排好后，准备收尾打包结果。

将`scheduled_resumed_reqs`队列中的请求并入`scheduled_new_reqs`队列。被抢占后的请求会释放KV，需要重头再算，和新请求是一样的。

所有要被调度的请求组装这一步运算需要的数据。之前属于running请求的组装这一步运算需要的增量，存量的已经在GPU侧了。新请求组装完整数据和全部KV块。

然后组装返回对象`SchedulerOutput`。

之后再做一些收尾工作。

- 更新每个待调度请求的`num_computed_tokens`和`num_in_flight_tokens`。`num_computed_tokens`是已安排去计算的数量，是乐观估计。`num_in_flight_tokens`是安排出去，但结果还没回来的在途数量。两者的差值是结果已经返回的部分。

- 更新`is_prefill_chunk`，看后面还有无未算完的内容。在开启批队列深度的情况下，对安排完就不再是chunk_prefill的请求加占位token。
  - 计算到chunk prefill中间的块时不用加占位，因为已知长度就是prompt的长度，后面还有要追赶的内容。
  - 计算到chunk prefill最后一块的时候需要加占位，因为已知长度就是prefill的长度，追赶已完成，不加占位的话没法继续计算。
  - decode时每轮排完就会加占位，所以没有这个问题。

- 重建`finished_req_ids`和`reset_preempted_req_ids`。这两个集合用于worker侧清理已完成请求和被抢占请求的信息。已经随`SchedulerOutput`打包好了，重建是为了下一个调度步使用。

最后返回`SchedulerOutput`，之后交给model runner执行。

# vLLM调度如何体现连续批处理

相对于静态批处理，vLLM的Scheduler通过以下方面实现了连续批处理的思路：

- 中途加入：每个调度步可以中途加入新请求，不必等待现有请求全部结束。
- 及时让位：每回收一批输出，就把已完成的请求移出`running`队列并释放KV，空出的资源下一轮就能给别的请求用。
- 资源不足时抢占：抢占机制保证了每一步都尽可能提高有效装箱率，更高效地推进请求。