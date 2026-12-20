---
layout: post
title: "理解vLLM 05 Engine Core 主循环"
date: 2026-12-20 22:00:00 +0800
categories: vLLM
tags: [vllm]
---

<figure class="diagram-image" style="--diagram-max-width: 1120px;">
  <button class="diagram-image__trigger" type="button" aria-label="放大查看Engine Core主循环run_busy_loop流程图">
    <img src="{{ '/assets/images/vllm/05/vLLM_05_a.png' | relative_url }}" alt="Engine Core主循环run_busy_loop流程：输入线程把请求送入input_queue，经waiting队列进入Scheduler；Scheduler结合running队列调度后把batch交给GPU Worker的batch_queue；结果返回后，新token写回对应请求，未完成的请求继续在循环中加工并流式返回中间token，已完成的请求进入output_queue，由输出线程返回">
  </button>
</figure>

本篇介绍scheduler外部的Engine Core主循环，聚焦于Qwen2.5-3B 单机单卡的场景，使用AsyncScheduler，批队列深度 max_concurrent_batches=2。

外部请求通过IO线程接收到Engine Core，由主循环处理，安排调度和执行，再将结果通过IO线程回传客户端。

主循环分为三部分：监测是否要shutdown、处理输入请求、执行引擎的一步（包含调度与计算）。

<section class="numbered-sections" markdown="1">

# 处理shutdown

每一轮循环检查现在是否需要shutdown，如果`EngineShutdownState`是`RUNNING`就继续正常工作，如果是`REQUESTED`就说明这一轮需要shutdown了。

shutdown分为两种方式：`abort`和`drain`。

`abort`代表立即中止全部请求。

- 从`running`、`waiting`、`skipped_waiting`三个队列中把所有请求全部清空。

- 从在途prefill集合中移除所有请求，在途prefill集合用于保存本轮结束后仍需继续 prefill 的请求，用于计算它们后续还要预留多少 KV 块。

- 在`finished_req_ids`中登记，用于这一轮中让GPU侧清理这些请求的状态。释放所有请求持有的所有KV块。

- 把每个请求状态置为`FINISHED_ABORTED`，把中止结果放入`output_queue`回传客户端。

`drain`代表不再新接收请求，存量请求还继续调度，调度完毕后退出。

无论是`abort`还是`drain`，之后状态都会变为`SHUTTING_DOWN`。进入`SHUTTING_DOWN`后不再接收新请求，继续处理`running`、`waiting`、`skipped_waiting`队列中已有的请求；等这些请求和剩余的清理工作都做完后，退出主循环。

# 处理输入请求

如果`input_queue`中暂时没有需要处理的请求，而且引擎空闲，就做一些空闲时可以做的工作。

- 执行之前登记的一些空闲回调函数，现在空闲了执行，把登记的回调函数全部运行完。

- 在互斥锁的保护下，清空`aborts_queue`之前的记录，给后面运行留一个干净的`aborts_queue`。

这些工作处理完后，就处理`input_queue`中的请求，如果引擎本来就有任务需处理，无需等待直接处理已到达的请求，然后执行引擎的一步，如果引擎空闲，且`input_queue`队列为空，就阻塞在这等待。

如果`input_queue`中有请求，或者阻塞等到了请求，就一直处理直到将`input_queue`中的请求挨个处理完。

请求分以下几种类型：

- WAKEUP：收到此请求后不处理，是为了在收到shutdown信号后发一条请求唤醒，走到下一轮的shutdown处理，否则会一直阻塞在等待请求的阶段，无法及时处理shutdown。

- ADD：添加新请求。

  - 先看一下现在是否是shutdown状态，如果是的话就不接收新请求。

  - 将新请求放入`waiting`或`skipped_waiting`队列，登记到scheduler。（一般使用agent多轮对话，每轮都是发送全新请求，所以在此不讨论流式会话的情形）

- ABORT：中止某条请求。和shutdown中`abort`的区别是，这里的ABORT请求一般是客户端主动发来的消息，中止某些请求；shutdown是引擎收到关闭信号，中止所有请求。处理过程基本一样，只是ABORT中止一些请求，shutdown中止所有请求。

- UTILITY：前端进程通过ZMQ发一条消息，让引擎进程执行一个方法，把返回值回传。一般运维、控制、查询类的操作会走这个类型。

# 执行引擎的一步

接收一些新请求后，接下来需要执行引擎的一步。本环境中使用AsyncScheduler，批队列深度max_concurrent_batches=2。

使用异步调度而非同步调度，是为了减少GPU等待，提高GPU利用率。如果同时只有一批任务，那么调度结果产出后，GPU才能计算，计算完再等待下次调度结果。同时有2批任务的话，可以在GPU计算第一批的同时，CPU进行第二批调度，充分利用GPU算力。

**如果有需要处理的工作**

首先看`running`和`waiting`队列中有无未完成的请求，以及有无待清理的已完成请求。如果有的话，让scheduler产出这一步的调度安排，再把这一批交给 GPU Worker 执行。GPU 执行是异步的：调度安排交出去后，CPU 不会待在那里等结果，而是先拿到一个稍后用来取结果的凭证；等真正需要结果时，再凭它等待结果返回。

如果这一批安排了 token 计算，并且不需要等待上一批的结构化输出结果，就把采样也交给 GPU Worker。这时拿到的凭证才对应这一批的最终结果。如果这一批没有安排计算，比如只剩清理已完成请求的通知，就不需要采样，直接把执行这一批时拿到的凭证当作结果凭证。

随后把这一批记入 `batch_queue` 的左端，里面包含三项内容：`future` 用来取本批的最终结果；`scheduler_output` 是这一轮的调度安排，回收结果时交给 Scheduler 核对；`exec_future` 是执行这一批时拿到的凭证，平时用不到，只在采样返回空、说明前面的执行失败时，用它取出原始异常。新批次从左端进入，回收时从右端取出，所以先提交的批次先被回收。

入队后，如果队列还没满，调度安排了计算而且后面还有请求可处理，本次调用就直接返回，暂时不取结果，等主循环下一轮再提交一批。等队列满了，或者暂时没有可提交的请求，才从右端取出最早提交的一批，等待它的结果返回；如果 GPU 还没算完，这里会阻塞等待。结果取回后，先处理执行期间到达的 ABORT 请求，再把结果交给 Scheduler：核销在途计数、过滤无效结果、给请求追加新 token，请求结束时释放它持有的 KV 块。取出的这一批结果就是这一步要返回的输出，返回值里的另一个布尔值表示本轮新提交的那一批有没有真正安排计算。

当这一批里有要求结构化输出的请求，而且它上一批生成的 token 还没取回时，采样会晚一步。计算结构化输出所需的掩码要用到上一批生成的 token；上一批结果还没取回时，CPU 这里只有输出占位，拿不到真实 token。不过这一批的计算仍可先交给 GPU Worker，因为 GPU 侧保留着上一批采样出的 token。于是这一批只提交计算、暂不采样；等取出上一批结果并更新 Scheduler 后，再为这一批取掩码、提交采样，最后把这一批记入 `batch_queue` 的左端。之后照常返回刚取出的上一批结果，以及本轮新提交的这一批有没有安排计算的布尔值。

**没有需要 Scheduler 处理的事情，但 `batch_queue` 中还有批次**

没有需要处理的事情，但 `batch_queue` 中还有批次，就不调度也不发送，只回收结果。

如果两边都是空的，就直接返回，没有需要调度和计算的东西。

**组装结果**

执行结果会按客户端分组，放进 `output_queue`。输出线程一直从 `output_queue` 里取，取到后就编码发送给对应客户端。每个引擎步都会产生一次输出并立即发送，所以客户端能逐步收到中间 token。