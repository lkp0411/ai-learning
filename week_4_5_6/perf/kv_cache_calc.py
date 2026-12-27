import json
from pathlib import Path

# 从 week_3 的 3B config.json 读真实参数
BASE = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = BASE / "week_3" / "models" / "qwen3b" / "config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = json.load(f)

num_layers = cfg["num_hidden_layers"]
num_kv_heads = cfg["num_key_value_heads"]
hidden_size = cfg["hidden_size"]
num_attention_heads = cfg["num_attention_heads"]
head_dim = hidden_size // num_attention_heads

print(f"层数: {num_layers}")
print(f"KV heads: {num_kv_heads}  (总 attention heads: {num_attention_heads})")
print(f"head_dim: {head_dim}")
print(f"hidden_size: {hidden_size}")

def kv_bytes(seq_len, bytes_per_elem=2):
    """
    KV cache 字节数 = 2（K和V） × 层数 × KV头数 × head_dim × seq_len × 每元素字节数
    fp16: 2B, q8: 1B, q4: 0.5B
    """
    return 2 * num_layers * num_kv_heads * head_dim * seq_len * bytes_per_elem

print("\n=== 每 token KV cache ===")
print(f"fp16: {kv_bytes(1, 2) / 1024:.1f} KB")
print(f"q8_0: {kv_bytes(1, 1) / 1024:.1f} KB")
print(f"q4_0: {kv_bytes(1, 0.5) / 1024:.1f} KB")

print("\n=== 每槽 4096 的 KV cache ===")
print(f"fp16: {kv_bytes(4096, 2) / 1024**2:.1f} MiB")
print(f"q8_0: {kv_bytes(4096, 1) / 1024**2:.1f} MiB")

print("\n=== 4 槽 × 4096 的总 KV ===")
print(f"fp16: {4 * kv_bytes(4096, 2) / 1024**2:.1f} MiB")

print("\n=== 8 槽 × 512（短 prompt 场景） ===")
print(f"fp16: {8 * kv_bytes(512, 2) / 1024**2:.1f} MiB")

print("\n=== 4 槽 × 4096（长 prompt RAG 场景） ===")
print(f"fp16: {4 * kv_bytes(4096, 2) / 1024**2:.1f} MiB")