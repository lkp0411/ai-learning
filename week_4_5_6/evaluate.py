import json
from retrieve import retrieve

def evaluate():
    with open("rag_evalset.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    total = len(dataset)
    # 我们只关心有没有捞出来，不考虑大模型怎么答
    hit_at_3 = 0
    hit_at_5 = 0
    fail_cases = []

    for item in dataset:
        if item["type"] == "no_answer":
            continue# 没答案的题不测 recal

        q = item["q"]
        gold_ids = item["gold_chunk_ids"]

        # 调 retrieve 拿 top-5
        results = retrieve(q,top_k=5)
        retrieved_ids = [res["chunk_id"] for res in results]

        # 算 Recall@k
        # 如果 gold_ids 里的任何一个 ID 出现在了 retrieved_ids 前 3 个里，算命中
        is_hit_3 = any(gid in retrieved_ids[:3] for gid in gold_ids)
        is_hit_5 = any(gid in retrieved_ids[:5] for gid in gold_ids)

        if is_hit_3:
            hit_at_3 += 1
        if is_hit_5:
            hit_at_5 += 1

        if not is_hit_5:
            fail_cases.append({"q":q,"gold":gold_ids,"got":retrieved_ids})

    valid_total = sum(1 for item in dataset if item["type"] != "no_answer")
    print(f"检索总题数: {valid_total}")
    print(f"Recall@3: {hit_at_3 / valid_total * 100:.2f}%")
    print(f"Recall@5: {hit_at_5 / valid_total * 100:.2f}%")

    if fail_cases:
        print("\n--- 检索失败案例（连 top-5 都没捞出来）---")
        for fc in fail_cases[:3]:
            print(f"问: {fc['q']} | 期望块: {fc['gold']} | 实际捞到: {fc['got']}")

if __name__ == "__main__":
    evaluate()