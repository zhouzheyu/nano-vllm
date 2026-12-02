import atexit # Python 标准库，用来登记 “解释器正常退出时要调用的函数”
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    # 用模型路径和运行参数搭起引擎：Config 配置、张量并行进程、主进程上的 ModelRunner 和 tokenizer、初始化 Scheduler、退出时回收进程。
    def __init__(self, model, **kwargs):
        # 1) 从 kwargs 里挑出 Config 认识的字段，构造全局配置
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        # 把块大小同步给 Sequence（它用类变量记 block_size）
        Sequence.block_size = config.kvcache_block_size
        # 2) ctx 是一个多进程上下文，在张量并行时，用 spawn 启动 rank>0 的 worker 子进程 
        ctx = mp.get_context("spawn")
        self.ps = [] # 子进程列表
        self.events = [] # 每个子 rank 一个 Event，rank 0 要“广播”时把列表里所有 event 都 set() 一遍。
        for i in range(1, config.tensor_parallel_size):
            # - event = ctx.Event()：进程间同步原语，本质上是一块操作系统级的信号量/命名事件，跨进程可见。它只有两个语义：
            # - event.set()：把标志置 1（多进程内任意一方都能调）
            # - event.wait()：阻塞，直到标志为 1
            # - event.clear()：清 0
            # 它不能传数据，只能表达“某个条件成立了”。这里它唯一的用途是：rank 0 喊一声“共享内存里有新指令了”。
            event = ctx.Event()
            # 启动每个子进程并运行 ModelRunner 类，传入 config、子 rank 和 event。
            # 注意构造函数最后会走到 self.loop() 里死循环阻塞，所以这个进程会一直活着，直到收到 "exit" 才 return 退出。
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # rank 0 的 ModelRunner 跑在主进程 
        self.model_runner = ModelRunner(config=config, rank=0, event=self.events)
        # 3) 分词器只在主进程持有，并把 EOS 回填到 config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        # 4) 调度器 + 退出清理
        self.scheduler = Scheduler(config)
        atexit.register(self.exit) # 正常退出时调用

    # 退出时通过同一套 RPC 给子进程发 "exit"，再 join 回收，避免残留进程。
    def exit(self):
        self.model_runner.call("exit")
        # 释放模型 runner 对象
        del self.model_runner
        # 回收子进程
        for p in self.ps:
            p.join()
    
    # 把一条 prompt 变成一个 Sequence 对象（token_ids + 采样参数），self.scheduler.add(seq) 放进 scheduler 的 waiting queue 
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    # 一次完整的迭代
    # self.scheduler.schedule() 得到 seqs 和 is_prefill
    # self.model_runner.call("run", seqs, is_prefill) 跑模型，得到 token_ids
    # self.scheduler.postprocess(seqs, token_ids, is_prefill) ，更新每条 seq 的 token 状态，判断 seq 是否生成结束，若结束则释放 KV、移出 running queue
    # return outputs 和 num_tokens
    def step(self):
        # 从 wating queue 里面选 batch
        seqs, is_prefill = self.scheduler.schedule()
        # 必须在 postprocess 之前统计，postprocess 会把 num_scheduled_tokens 清零 
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        # 跑模型 + 采样
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 后处理
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    # 判断是否所有请求都生成完毕
    def is_finished(self):
        return self.scheduler.is_finished()

    # 批量生成：遍历所有请求 self.add_request，然后跑若干轮 self.step，直到满足 self.is_finished，也就是 waiting 和 running 队列都为空，return outputs。
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        # 逐个 self.add_request
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            # 跑一步，拿回本步完成的序列
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        # 序列完成的先后顺序和提交顺序不同，按 seq_id 排序还原
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs

