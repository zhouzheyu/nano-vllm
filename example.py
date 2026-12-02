import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    # 1) 构造引擎：本地路径 + 全局开关
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)
    # 2) 定义采样策略
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    # 3) Chat 模型先套对话模板，再交给引擎
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    # 4) 批量生成：每个元素是 {"text": ..., "token_ids": ...}
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
