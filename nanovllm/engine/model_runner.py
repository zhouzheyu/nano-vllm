import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        # 用 NCCL 初始化进程组，绑定本 rank 的 GPU，把默认 dtype 设成模型的 dtype
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        # 构造 Qwen3ForCausalLM，并从 safetensors 加载本 rank 的权重。
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        # token 采样器
        self.sampler = Sampler()
        # 先做一遍 warm up，测出激活显存峰值
        self.warmup_model()
        # 再把剩余显存切成 KV block
        self.allocate_kv_cache()
        # 如果没开启 enforce_eager，就预先捕获 decode 的 CUDA Graph
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # TP>1 时建立共享内存，rank>0 进入 loop 等待指令
        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                # rank>0 进入 loop 等待指令
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self): # rank > 0 在 __init__ 末尾进入，不再返回
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):                             # rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):        # rank 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little") # 前 4 字节写长度
        self.shm.buf[4:n+4] = data
        for event in self.event:                    # rank 0 持有所有 worker 的 Event
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args) # # ① 序列化写共享内存 → ② set 所有 event
        method = getattr(self, method_name, None)
        return method(*args) # # ③ rank 0 自己也执行同一个方法

    # 用假序列跑一次最大规模 prefill，测出激活峰值
    def warmup_model(self):
        torch.cuda.empty_cache()
        # 峰值统计从这里重新开始
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        # 没有 block_table 的假序列
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    # 把剩余显存切成 KV block，并绑定到逐层 Attention
    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        # 整张卡已占用的显存
        used = total - free
        # warmup 期间的分配峰值
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 本 rank 负责的 KV 头
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        # 本 rank 最多可以放的 KV block 数
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        # 一个 block 的内存空间 = 2 x num_hidden_layers x block_size x num_kv_heads x head_dim x dtype.itemsize
        # 所以本 rank 最多可以放的 KV block 内存空间为：
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        # 按顺序绑定到每层 Attention
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    # 在 self.prepare_prefill 和 self.prepare_decode 中，把若干请求的 block_table 拼成二维张量，短处用 -1 做 padding。
    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    # =========================================================================
    # prepare_prefill：把本轮要 prefill 的若干条序列拍平成一维张量。做slot_mapping，返回 input_ids, positions
    # -------------------------------------------------------------------------
    def prepare_prefill(self, seqs: list[Sequence]):
        # 一维扁平数组：所有序列「本轮要算」的 token 首尾相接。例：[A0..A9, B4, B5]
        input_ids = []
        # 与 input_ids 一一对应的绝对位置（RoPE 用）。B 从 4 开始，不是从 0 开始。例：[0..9, 4, 5]
        positions = []
        # flash_attn_varlen_func 的「变长边界」表示法：一串累积长度。
        # 第 s 条序列在拍平数组里的切片是 [cu[s]:cu[s+1]]。
        # Q / K 各一份，且两者长度可以不同（K 侧更长 = 读了缓存）。
        cu_seqlens_q = [0]  # 例：[0, 10, 12]
        cu_seqlens_k = [0]  # 例：[0, 10, 16]
        max_seqlen_q = 0
        max_seqlen_k = 0
        # 与 input_ids 一一对应：本轮新算出的 K/V 该写进 KV Cache 的第几行。
        # 行号 = 物理块号 × block_size + 块内偏移（即一颗 KV 头对应的 slot）
        # 例如 slot_mapping = [28..31, 32...35, 36, 37, 20, 21]
        slot_mapping = []
        # 只有「要读缓存」时才需要它；None 表示 K 就是本轮现算出来的 k/v
        block_tables = None
        for seq in seqs:  # 遍历本轮调度的每条序列
            start = seq.num_cached_tokens  # 已经在 Cache 里的 token 数（前缀缓存 / chunk 续算）
            seqlen_q = seq.num_scheduled_tokens  # 本轮只算这么多
            end = start + seqlen_q  # 本轮算到哪个下标（不含）
            seqlen_k = end  # K 侧要从 0 看到 end
            # 只取 [start, end) 这一段送进模型 —— 缓存命中的部分被整体跳过
            # 例：A 取 10 个；B 只取下标 4、5 这 2 个
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end)) 
            # 追加边界：Q 加 seqlen_q，K 加 seqlen_k（两者从这里开始分叉）
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            # 这个 if 主要是针对 warmup 序列的，没有物理块，没地方写 KV，所以不用算 slot_mapping。
            # 对于真正调度的序列，之前在 scheduler 就已经做了 block_manager.allocate(seq, num_cached_blocks)，所以不可能为空。
            if not seq.block_table:
                continue
            # 开始给每个请求的 [start, end) 都做 slot 映射，并加入 slot_mapping
            start_block = start // self.block_size  # 第一个要写的块
            end_block = (end + self.block_size - 1) // self.block_size  # 最后一个要写的块 + 1
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:  # 首块可能只写后半截（前面那截在缓存里，不重写）
                    slot_start += start % self.block_size
                if i != end_block - 1:  # 中间的块整块都写
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:  # 尾块可能只写前半截（还没填满）
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                # 这段 range 的长度加起来正好 = 本序列本轮要算的 token 数
                slot_mapping.extend(range(slot_start, slot_end))
        # 接着上面的例子看 slot_mapping 是怎么来的：
        #   A：start=0,end=10。块 7 → [28,29,30,31]，块 8 → [32,33,34,35]，块 9 是尾块，只写 10-2*4=2 个 → [36,37]
        #   B：start=4,end=6。缓存块 3 完全不进 slot_mapping（既不重算也不重写）；start_block=1 → 物理块 5，块内偏移 4%4=0 → [20,21]
        # 只要有一条序列「K 比 Q 长」，说明这批里有人在读缓存，就得传 block_tables。
        # （chunked prefill 续算时 start>0，同样会触发）
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:  # 前缀缓存 / chunk 续算
            block_tables = self.prepare_block_tables(seqs)
        # 转 GPU 张量
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 注意：只有 (input_ids, positions) 是 return 出去的；
        # 其余这些「旁路信息」通过全局 Context 交给 layers/attention.py 使用
        # （见 utils/context.py 的 set_context / get_context）
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    # =========================================================================
    # prepare_decode：decode 阶段，每步每条序列只喂 1 个 token
    # -------------------------------------------------------------------------
    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []     # 每条序列的 last_token（1 个）
        positions = []     # 每个新 token 的绝对位置 = len(seq)-1
        slot_mapping = []  # 每个新 token 的 K/V 写入哪一行
        context_lens = []  # 每条序列含新 token 的总长度
        for seq in seqs:
            input_ids.append(seq.last_token)  # 只喂上一步采样出来的那一个 token
            positions.append(len(seq) - 1)  # 它在整条序列里的绝对位置（RoPE 用）
            context_lens.append(len(seq))  # 含新 token 在内的总长度，attention 靠它决定读多少 K/V
            # 新 token 一定落在最后一块，块内偏移 = last_block_num_tokens - 1
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # decode 阶段历史 K/V 全在 Cache 里，所以每次都构造 block_tables
        block_tables = self.prepare_block_tables(seqs)
        # is_prefill=False：attention 走 flash_attn_with_kvcache 分支（q 会被 unsqueeze(1)）
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    # return 每条序列的采样温度
    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
