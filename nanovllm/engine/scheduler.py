from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs # 一次调度的最多 seq 数
        self.max_num_batched_tokens = config.max_num_batched_tokens # 一次调度的最多 token 数
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque() # 尚未完成 prefill 的序列（新请求、chunked 未算完、或者被抢占）
        self.running: deque[Sequence] = deque() # prefill 已完成、正在逐步 decode 的序列

    # waiting 和 runing 队列都为空，调度结束
    def is_finished(self):
        return not self.waiting and not self.running

    # 新请求进来，加入 waiting 队列
    def add(self, seq: Sequence):
        self.waiting.append(seq)

    # 返回本轮决定调度的 seq, is_prefill
    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # 阶段一：prefill 优先。只要 waiting 里还有 seq，本轮就只做 prefill；
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            # 只看队头，保证先来先服务
            seq = self.waiting[0]
            # 本轮还剩多少 token 预算（max_num_batched_tokens 是这一批所有 seq 的 token 总数上限）
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            # [A] block_table 为空 = 这条 seq 现在还没占着任何 KV 块。
            # 可能是全新请求，也可能是被抢占过的 seq（preempt -> deallocate 会把 block_table 清空）。
            # can_allocate 干两件事：前缀匹配 + 估算空闲块够不够给新块用
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            # [B] block_table 非空 = 之前已经分配过块且没被释放，
            # 实际只有「chunked prefill 上一轮没算完」的 seq 会走到这里，接着算剩下的部分
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # 预算装不下这条 seq 的全部剩余 token，且本轮已经排上了别的 seq：不硬塞，收手留给下一轮
            if remaining < num_tokens and scheduled_seqs:
                break
            # 真正分配 KV 块，只对 [A] 做 block_manager.allocate(seq, num_cached_blocks)。[B] 之前已经分配过 KV 了。
            # 前缀命中的块只加 ref_count 共享，剩余块从空闲队列新拿，同时把 seq.num_cached_tokens 设成命中部分的长度。
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            # 决定这条 seq 本轮算多少 token。只有「本轮第一条」会被预算截断（chunked prefill，先算一部分），排在它后面的 seq 一定是整段一次算完。
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            # 之前算的 + 本轮算的 = 总 token 数，说明整段都算完了：prefill 结束，转 RUNNING，离开 waiting 进 running。
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            # 加入 scheduled_seqs
            scheduled_seqs.append(seq)

        # 本轮排上了 prefill 就直接返回，prefill 和 decode 不混批
        if scheduled_seqs:
            return scheduled_seqs, True

        # 阶段二：decode。能走到这里说明 waiting 里没有能排上的 seq
        # wating 队列为空，转向 running 队列，做 decode 调度
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            # 如果当前 decode 要写的那份 KV 没有地方放（要开新块且空闲 block 数 < 1）
            while not self.block_manager.can_append(seq):
                # 抢占 running 队尾的序列 
                if self.running:
                    self.preempt(self.running.pop())
                # 没有别人可牺牲，牺牲自己
                else:
                    self.preempt(seq)
                    break
            # 反之，decode 要写的那份 KV 有地方放了，就分配一个 token。要开新块就开新块，否则直接加入调度队列就好
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        # 这里 scheduled_seqs 一定非空：running 非空时，要么调度成功，要么被抢占进 waiting 等下一轮
        assert scheduled_seqs
        # 上面 popleft 打乱了 running 顺序，这里把本轮选中的 seq 按原顺序放回队头，保持服务顺序稳定
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    # 抢占 running 队列中的序列，self.block_manager.deallocate(seq) 释放 KV cache，加入 waiting 队列
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # 一次迭代的后处理，模型算完、采样出 token 后，引擎调用 scheduler.postprocess
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq) # 给 seq 本轮新填满的块登记哈希
            seq.num_cached_tokens += seq.num_scheduled_tokens # 更新 seq.num_cached_tokens
            seq.num_scheduled_tokens = 0
            # seq 的 chunked prefill 还没算完：丢弃本轮采样结果
            if is_prefill and seq.num_cached_tokens < seq.num_tokens: 
                continue
            # 追加采样出新的 token
            seq.append_token(token_id)
            # seq 生成结束，释放 KV cache，移出 running 队列
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)


