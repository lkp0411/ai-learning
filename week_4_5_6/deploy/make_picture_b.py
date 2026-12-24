"""画 A/B 两组「并发 vs 吞吐」对比图 -> bench_curve_ab.png"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

with open("scan_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

concs = ["1", "2", "4", "8"]
fig, ax = plt.subplots(figsize=(8, 5))
styles = {"A": ("-c 4096 -np 4（基线）", "o", "C0"),
          "B": ("-c 4096 -np 8", "s", "C1")}
for g, (label, marker, color) in styles.items():
    ys = [data[g]["throughput"][c] for c in concs]
    ax.plot([int(c) for c in concs], ys, marker=marker, color=color, label=label)
    for x, y in zip(concs, ys):
        ax.annotate(f"{y:.0f}", (int(x), y), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=9, color=color)

ax.set_xlabel("并发数")
ax.set_ylabel("吞吐 (tokens/s)")
ax.set_title("llama.cpp Q4_K_M：并发 vs 吞吐（A/B 两组）")
ax.set_xticks([1, 2, 4, 8])
ax.set_ylim(0, max(data["B"]["throughput"].values()) * 1.18)
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("bench_curve_ab.png", dpi=150)
plt.close()
print("saved bench_curve_ab.png")
