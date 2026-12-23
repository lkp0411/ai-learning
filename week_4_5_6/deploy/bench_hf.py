import json
import os
import time
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

# 改这里成你机器上的 3B transformers 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../../week_3/models/qwen3b")

print("加载 HF 模型...")
tok = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,torch_dtype="auto",device_map="auto"
)
model.eval()

def load_questions(path=None, n=10):
    if path is None:
        path = os.path.join(BASE_DIR, "../rag_evalset.jsonl")
    qs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qs.append(json.loads(line)["q"])
    return qs[:n]

def one_hf_request(question,max_new_tokens=128):
    start = time.perf_counter()
    msgs = [{"role":"user","content":question}]
    text = tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    inputs = tok(text,return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tok,skip_prompt=True,skip_special_tokens=True)
    kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        streamer=streamer,
        pad_token_id=tok.eos_token_id,
    )

    t = Thread(target=model.generate,kwargs=kwargs)
    t.start()

    first_time = None
    n_chunks = 0
    for chunk in streamer:
        if first_time is None and chunk.strip():
            first_time = time.perf_counter()
        n_chunks += 1

    t.join()
    end = time.perf_counter()
    total = end - start
    ttft = first_time - start if first_time else None
    return {"ttft": ttft, "total": total, "tokens": n_chunks}

if __name__ == "__main__":
    qs = load_questions()

    print("\n=== 并发 1 ===")
    r1 = one_hf_request(qs[0])
    print(r1, "tok/s=", r1["tokens"] / r1["total"])

    print("\n=== 并发 4（线程池模拟） ===")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(one_hf_request,qs[:4]))
    wall = time.perf_counter() - t0
    total_tokens = sum(r["tokens"] for r in results)
    print(f"wall={wall:.2f}s  total_tokens={total_tokens}  throughput={total_tokens/wall:.2f} tok/s")
    print(json.dumps(results, ensure_ascii=False, indent=2))