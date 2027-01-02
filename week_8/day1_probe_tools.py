"""
day1_probe_tools.py — 验证 llama-server 是否支持 OpenAI tools 字段。

只验证「模型会不会返回 tool_calls」，不执行任何工具。
"""
import json
import httpx

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen2.5-3b-q4"

# 先定义 2 个工具（和明天 tools.py 里的名字/参数一致）
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "在本地知识库中检索相关片段。当用户问题涉及政策、统计数据、事实，且你不确定答案时调用。返回带编号的资料片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索用的关键词或问题，尽量简短"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回片段数量，默认 5",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，支持加减乘除、括号、百分比。涉及数字计算时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 (1387.5 / 1662.6) * 100"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]


def probe():
    payload = {
        "model":MODEL,
        "messages": [
            {"role": "user", "content": "2025年中国新能源汽车出口量是多少？请查资料回答。"}
        ],
        "tools":TOOLS,
        "tool_choice": "auto",
        "temperature": 0.1,
        "max_tokens": 300,
    }

    print(">>> 发送请求...")
    r = httpx.post(URL,json=payload,timeout=120)
    r.raise_for_status()
    data = r.json()

    msg = data["choices"][0]["message"]

    print("\n=== 完整 message ===")
    print(json.dumps(msg, ensure_ascii=False, indent=2))

    print("\n=== 解析 ===")
    tcs = msg.get("tool_calls")
    if tcs:
        print(f"✅ 返回了 {len(tcs)} 个 tool_calls")
        for i,tc in enumerate(tcs):
            fn = tc.get("function",{})
            print(f"\n--- tool_call #{i+1} ---")
            print(f"  id        : {tc.get('id')}")
            print(f"  type      : {tc.get('type')}")
            print(f"  name      : {fn.get('name')}")
            print(f"  arguments : {fn.get('arguments')}")
            # arguments 是 JSON 字符串，解析出来看
            try:
                args = json.loads(fn["arguments"])
                print(f"  parsed    : {args}")
            except Exception as e:
                print(f"  ❌ arguments 不是合法 JSON: {e}")
    else:
        print("❌ 没有 tool_calls。模型直接用文本回答了：")
        print(msg.get("content"))
        print("\n可能原因：--jinja 没开 / 模板不支持 tools / 模型认为不需要工具")


if __name__ == "__main__":
    probe()