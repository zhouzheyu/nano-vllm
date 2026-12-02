from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id # 物理块编号
        self.ref_count = 0 # 引用计数：几条序列在共享这块
        self.hash = -1 # 块内容的哈希（-1 表示还没填满、没登记）
        self.token_ids = [] # 块内 token（用于校验前缀是否真的相同）

    def update(self, hash: int, token_ids: list[int]): # 块被填满、算好哈希时登记
        self.hash = hash
        self.token_ids = token_ids

    def reset(self): # 从空闲队列取出、分配给新序列时
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict() # 哈希表：哈希 → 块号
        self.free_block_ids: deque[int] = deque(range(num_blocks)) # 空闲 block 队列（先进先出）
        self.used_block_ids: set[int] = set() # 已使用 block 集合

    # 给 token_ids 算哈希
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # 分配单个 block，从 free_block_ids 队头取出，并加入 used_block_ids。
    def _allocate_block(self) -> int:
        # 从空闲 block 队列取队头
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        # 这块以前登记过哈希，且哈希表里还有它。要被重新分配了，先把哈希表里的记录删掉
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    # 释放单个 block，从 used_block_ids 中移除，并加入 free_block_ids。
    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 新请求进来，先做 prefix cache前缀匹配，然后判断空闲 block 队列是否足够给新请求分配 blocks。
    # 如果可以分配 len(self.free_block_ids) >= num_new_blocks，返回已缓存的 blocks 数 num_cached_blocks；否则返回 -1。
    def can_allocate(self, seq: Sequence) -> int: 
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks()
        for i in range(seq.num_blocks() - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    # 分配 seq 占用的所有 num_blocks 个 block。 
    # 对前 num_cached_blocks 个 block，更新 block_table 并更新 ref_count。
    # 对剩下的 block，调用 self._allocate_block()，并更新 block_table。
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    # 回收 seq 占用的所有 block，对它占用的每个 block.ref_count -= 1， 引用数降为 0 就 self._deallocate_block(block_id)。
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # decode 阶段每步只追加 1 个 token，先「判断」还有没有地方写。scheduler 用它在 decode 前决定「能不能安全地多算一步」，返回 False 就去抢占。
    # 只做判断、不分配（真正的分配在下面的 may_append 里）。
    # 什么时候必须开一块新的？当它是新块的第 0 个元素时。
    # 注意 seq.token_ids 里已经包含了本轮要算的这个 token（scheduler.postprocess 里 append 的）
    def can_append(self, seq: Sequence) -> bool:
        # 等价写法：需要新块 ⟺ (len(seq) - 1) % block_size == 0
        need_new_block = len(seq) % self.block_size == 1
        if need_new_block:
            # 只要还剩 1 个空闲块就够；为空说明 KV Cache 已满 → 让 scheduler 去抢占
            return len(self.free_block_ids) >= 1
        # 新 token 落在已有的最后一块里，不用分配
        return True

    # 如果当前 decode 需要分配新块，就调用 seq.block_table.append(self._allocate_block())，并更新 block_table。
    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    # 块填满之后调用 hash_blocks 更新哈希表。
    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size # 本轮之前已填满的块数
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size # 本轮之后已填满的块数
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1 # 上一轮最后一个块的哈希
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id

