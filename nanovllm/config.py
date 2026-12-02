import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512 # 最大并发序列数
    max_model_len: int = 4096 # 单条序列最大长度
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False # True 则禁用 CUDA Graph
    hf_config: AutoConfig | None = None # 在 __post_init__ 里加载的 HF 配置
    eos: int = -1 # EOS token id（初始化后由 tokenizer 填入）
    kvcache_block_size: int = 256 # # 每个 KV 块容纳的 token 数，vLLM 里面是 16
    num_kvcache_blocks: int = -1 # KV 块总数（运行时按显存推算）

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
