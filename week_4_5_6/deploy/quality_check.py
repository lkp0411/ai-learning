import json
import argparse
from pathlib import Path

import httpx

# 项目根目录：deploy/ 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent#.resolve()：转成绝对路径    .parent：上一级目录
EVALSET_PATH = PROJECT_ROOT / "rag_evalset.jsonl"
OUT_PATH = PROJECT_ROOT / "quality_check_result.jsonl"

def load_questions(n=10):
    items = []
    with open(EVALSET_PATH,"r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    return items[:n]

def ask(question,model_alias,url):
    payload = {
        "model":model_alias,
        "messages":[{"role":"user","content":question}],
        "max_tokens":200,
        "temperature":0.1,
    }
    resp = httpx.post(url,json=payload,timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]#resp.json() 把响应体解析成字典。

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias",default="qwen2.5-3b-q8", help="llama-server 启动时的 --alias")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--n",type=int,default=10)
    args = ap.parse_args()

    items = load_questions(args.n)
    results = []

    for i,it in enumerate(items,1):
        q = it["q"]
        print(f"[{i}/{len(items)}] {q}")
        ans = ask(q,args.alias,args.url)
        print(f"A:{ans[:200]}...\n")
        results.append({
            "id":it["id"],
            "type": it["type"],
            "question": q,
            "answer": ans,
        })

    with open(OUT_PATH,"w",encoding="utf-8") as f:
        json.dump(results,f,ensure_ascii=False,indent=2)

    print(f"已写入 {OUT_PATH}")


if __name__ == "__main__":
    main()