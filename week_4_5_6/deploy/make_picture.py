import json
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

with open("bench_result.json", "r", encoding="utf-8") as f:
    data = json.load(f)

concs = sorted(int(k) for k in data)
ttft_p50 = [data[str(c)]["ttft_p50"] * 1000 for c in concs]
total_p95 = [data[str(c)]["total_p95"] * 1000 for c in concs]
throughput = [data[str(c)]["throughput_tok_s"] for c in concs]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(concs, ttft_p50, marker="o", label="TTFT P50 (ms)")
axes[0].plot(concs, total_p95, marker="s", label="总延迟 P95 (ms)")
axes[0].set_xlabel("并发数")
axes[0].set_ylabel("延迟 (ms)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(concs, throughput, marker="o")
axes[1].set_xlabel("并发数")
axes[1].set_ylabel("吞吐 (tokens/s)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("bench_curve.png", dpi=150)
plt.close()