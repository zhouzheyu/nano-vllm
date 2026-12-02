from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64 # 最多生成多少个 token
    ignore_eos: bool = False # 是否忽略 EOS token

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
