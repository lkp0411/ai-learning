import json
from pathlib import Path

from transformers import AutoTokenizer

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
OUT = Path(__file__).resolve().parent / "prompts.jsonl"
# 用 week_3 里已有的 Qwen3B 分词器精确数 token（比“1 token≈1.5 字”的估算靠谱）
TOKENIZER_DIR = Path(__file__).resolve().parents[2] / "week_3" / "models" / "qwen3b"
PREFIX = "资料:\n"
SUFFIX = "\n问题:根据以上资料，专家系统为什么会崩溃？"

def read_chunks():
    """把 docs 里的文档按段落切开，凑素材池"""
    chunks = []
    for f in sorted(DOCS_DIR.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        for para in text.split("\n\n"):
            para = para.strip()
            if len(para) > 50:
                chunks.append(para)
    return chunks

def count_tokens(tok, text):
    return len(tok.encode(text, add_special_tokens=False))

def build_prompt(target_tokens, chunks, start, tok):
    """
    按 target_tokens 精确拼一个 prompt（用 Qwen3B tokenizer 数 token）：
    - 前面用资料块填充，放不下就在段落中间截断
    - 末尾放一个问题
    """
    body = ""
    i = start
    while i < len(chunks) and count_tokens(tok, PREFIX + body + chunks[i] + "\n\n" + SUFFIX) <= target_tokens:
        body += chunks[i] + "\n\n"
        i += 1
    if i < len(chunks):
        # 下一段太长，二分截断它来尽量贴近目标
        para = chunks[i]
        lo, hi, best = 0, len(para), body
        while lo <= hi:
            mid = (lo + hi) // 2
            trial = body + para[:mid]
            if count_tokens(tok, PREFIX + trial + "\n\n" + SUFFIX) <= target_tokens:
                best = trial
                lo = mid + 1
            else:
                hi = mid - 1
        body = best
        i += 1
    return PREFIX + body + SUFFIX, i

if __name__ == "__main__":
    chunks = read_chunks()
    print(f"素材池共{len(chunks)}段")
    if not chunks:
        raise SystemExit("docs目录没找到内容")
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))

    tiers = [
        ("short",40),
        ("medium",800),
        ("long",2000),
        ("xlong",3500),
    ]
    rows = []
    cursor = 0
    for tier, target in tiers:
        prompt, cursor = build_prompt(target, chunks, cursor % len(chunks), tok)
        n_tok = count_tokens(tok, prompt)
        rows.append({
            "tier": tier,
            "target_tokens": target,
            "actual_tokens": n_tok,
            "prompt": prompt,
        })
        print(f"{tier}: 目标约 {target} token，实际 {n_tok} token（{len(prompt)} 字符）")

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"已写入{OUT}")
