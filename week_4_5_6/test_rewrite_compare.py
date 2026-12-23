"""对比 1.5B / 3B 的多轮查询改写效果（可选实验）。

用法：
    python test_rewrite_compare.py            # 1.5B（默认路径）
    QWEN_MODEL=... python test_rewrite_compare.py   # 3B
"""
import os
import time

from transformers import AutoModelForCausalLM, AutoTokenizer

from rewrite import rewrite_query

MODEL = os.environ.get(
    "QWEN_MODEL",
    os.path.join("..", "week_3", "models", "qwen1.5b"),
)

CASES = [
    (
        [
            {"role": "user", "content": "2025年中国新能源汽车出口量是多少？"},
            {"role": "assistant", "content": "261.5万辆"},
        ],
        "它的国内销量呢？",
        "2025年中国新能源汽车的国内销量是多少？",
    ),
    (
        [
            {"role": "user", "content": "“十五五”规划纲要是什么时候表决通过的？"},
            {"role": "assistant", "content": "2026年3月11日由十四届全国人大四次会议表决通过。"},
        ],
        "那它提出的研发经费目标是多少？",
        "“十五五”规划提出的全社会研发经费投入年均增长目标是多少？",
    ),
]


def main():
    print(f"模型: {MODEL}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype="auto", device_map="auto")

    for i, (history, current, expect) in enumerate(CASES, 1):
        t0 = time.time()
        out = rewrite_query(history, current, tok, model)
        print(f"\n#{i} 耗时 {time.time() - t0:.1f}s")
        print(f"  最新提问: {current}")
        print(f"  改写结果: {out}")
        print(f"  期望参考: {expect}")


if __name__ == "__main__":
    main()
