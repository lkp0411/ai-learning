import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

# 1. 加载模型
model = SentenceTransformer("./models/bge-small-zh-v1.5")

# 2. 准备一句话和它的两个维度
sent1 = "如何降低模型推理成本"
sent2 = "怎么减少大模型部署开销"

# 编码得到向量 [1, 512]
vec1 = model.encode(sent1,convert_to_tensor=True)
vec2 = model.encode(sent2,convert_to_tensor=True)

# ==========================================
# 🔥 任务：手写余弦相似度（不许调 F.cosine_similarity）
# ==========================================
# 提示：
# 1. 点积：torch.dot(vec1, vec2)
# 2. 模长：torch.norm(vec1) 和 torch.norm(vec2)
# 3. 把点积除以两个模长的乘积

my_cosine = torch.dot(vec1,vec2) / (torch.norm(vec1) * torch.norm(vec2))

# 调库对照
lib_cosine = F.cosine_similarity(vec1.squeeze(0),vec2.unsqueeze(0))

print(f"手写结果: {my_cosine.item():.6f}")
print(f"调库结果: {lib_cosine.item():.6f}")

pairs = [
    ("如何降低模型推理成本", "怎么减少大模型部署开销", "同义"),
    ("如何降低模型推理成本", "今天天气真不错阳光明媚", "无关"),
    ("苹果手机今天降价了", "这个苹果真好吃", "同词不同义")
]

print("\n--- 相似度对照实验 ---")
for a,b,relation in pairs:
    v1 = model.encode(a,convert_to_tensor=True)
    v2 = model.encode(b,convert_to_tensor=True)
    score = torch.dot(v1, v2) / (torch.norm(v1) * torch.norm(v2))
    print(f"【{relation}】相似度: {score.item():.4f}")
    print(f"  A: {a}")
    print(f"  B: {b}\n")