import json
import matplotlib.pyplot as plt
from retrieve import retrieve

# 读测试集（用扩容后重标 gold 的版本）
with open("rag_evalset_v2.jsonl","r",encoding="utf-8") as f:
    data = [json.loads(l) for l in f if l.strip()]

rows = []
for it in data:
    results = retrieve(it["q"],top_k=5,use_rerank=False)
    # 用向量分，不是 rerank 分
    top1 = results[0].get("vec_score",results[0]["score"]) if results else 0.0
    #如果检索结果为空（几乎不会发生），给 0.0 防止崩
    #如果字典 d 里有 "key"，就返回它的值；
    #如果没有 "key"，就返回你给的默认值，而且不会报错。
    rows.append({
        "id" : it["id"],
        "type": it["type"],
        "top1": top1,
    })

# 导出分数
with open("scores.json","w",encoding="utf-8") as f:
    json.dump(rows,f,ensure_ascii=False,indent=2)

# 扫描 0.40 -> 0.60，步长 0.02
thresholds = [round(0.40 + 0.02 * i,2) for i in range(11)]
no_ans = [r for r in rows if r["type"] == "no_answer"]
ans = [r for r in rows if r["type"] != "no_answer"]

refuse_rate = []
false_refuse_rate = []

for t in thresholds:
    # no_answer 题：top1 < t 才算正确拒答
    correct_refuse = sum(1 for r in no_ans if r["top1"] < t)
    refuse_rate.append(correct_refuse / len(no_ans))
    # 可答题：top1 < t 会被误拒（本该回答却触发拒答阈值）
    wrong_refuse = sum(1 for r in ans if r["top1"] < t)
    false_refuse_rate.append(wrong_refuse / len(ans))

for t,rr,fr in zip(thresholds,refuse_rate,false_refuse_rate):
    print(f"t={t:.2f}  正确拒答率={rr*100:5.1f}%  误拒率={fr*100:5.1f}%")

# 画图
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.figure(figsize=(10,6))
plt.plot(thresholds,[x * 100 for x in refuse_rate],marker="o",label="正确拒答率")
plt.plot(thresholds, [x * 100 for x in false_refuse_rate], marker="s", label="误拒率")
plt.xlabel("阈值 t")
plt.ylabel("比例 (%)")
plt.title("阈值扫描：正确拒答率 vs 误拒率")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("threshold_scan.png", dpi=150)
plt.close()