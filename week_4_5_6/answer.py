import os
import re
import json
from retrieve import retrieve
from verify import check_groundedness
import time
import httpx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BACKEND = os.environ.get("RAG_BACKEND", "local")  # local | http
LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLAMA_ALIAS = os.environ.get("LLAMA_ALIAS", "qwen2.5-3b-q4")

REFUSAL = "根据现有资料，无法确定。"

def _first_existing(*paths):
    for p in paths:
        if p and os.path.isdir(p):
            return p
    return paths[-1]

model_path = _first_existing(
    os.environ.get("QWEN_MODEL"),
    os.path.join(BASE_DIR, "models", "Qwen2.5-1.5B-Instruct"),
    os.path.join(BASE_DIR, "..", "week_3", "models", "qwen1.5b"),
)

# 只有 local 模式才加载 transformers 模型，http 模式不占显存
tok = None
model = None
if BACKEND == "local":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = _first_existing(
        os.environ.get("QWEN_MODEL"),
        os.path.join(BASE_DIR, "models", "Qwen2.5-1.5B-Instruct"),
        os.path.join(BASE_DIR, "..", "week_3", "models", "qwen1.5b"),
    )
    print("正在加载 Qwen 模型...")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
else:
    print(f"使用 HTTP 后端: {LLAMA_URL} (alias={LLAMA_ALIAS})")

def generate_text(messages,max_tokens=300,temperature=0.1):
    """统一生成入口：local 走 transformers，http 走 llama-server。"""
    if BACKEND == "http":
        payload = {
            "model": LLAMA_ALIAS,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        r = httpx.post(LLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    # local 分支
    text = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs = tok(text,return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(
        out[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True,
    ).strip()

def rewrite_query(history,current_query):
    """多轮指代改写。history 为空直接返回原句。"""
    if not history:
        return current_query

    history_text = ""
    for msg in history[-4:]:
        role = "用户" if msg.get("role") == "user" else "助手"
        history_text += f"{role}:{msg.get('content','')}\n"

    system_prompt = (
        "你是一个查询改写助手。请结合历史对话，把用户最新提问中的代词替换成具体实体，"
        "输出一个不依赖上下文的完整问题。只输出这一句问题，不要解释。"
    )
    user_content = f"""示例：
历史对话：
用户：2025年中国新能源汽车出口量是多少？
助手：261.5万辆
最新提问：它的国内销量呢？
改写结果：2025年中国新能源汽车的国内销量是多少？

现在请改写：
历史对话：
{history_text}
最新提问：{current_query}
改写结果："""

    msgs = [
        {"role":"system","content":system_prompt},
        {"role": "user", "content": user_content},
    ]
    rewritten = generate_text(msgs,max_tokens=60,temperature=0.1)

    for prefix in ["改写结果:","改写后的问题:","问题:"]:
        if rewritten.startswith(prefix):
            rewritten = rewritten[len(prefix):].strip()
    return rewritten or current_query

def _build_context(results):
    parts = []
    for i, res in enumerate(results):
        parts.append(f"[{i+1}] 来源：{res['source']}\n内容：{res['text']}")
    return "\n\n".join(parts)

def ask_rag(query, top_k=5, use_rerank=False,history=None):
    """返回 (answer, results, info)"""
    timing = {}
    t_start = time.perf_counter()

    # 1. 改写
    t0 = time.perf_counter()
    rewritten = rewrite_query(history,query) if history else query
    t1 = time.perf_counter()
    timing["rewrite_ms"] = (t1 - t0) * 1000

    # 2. 检索
    results = retrieve(rewritten, top_k=top_k, use_rerank=use_rerank)
    t2 = time.perf_counter()
    timing["retrieve_ms"] = (t2 - t1) * 1000

    context = _build_context(results)

    # Prompt：强制输出 JSON
    system_prompt = "你是一个严谨的文档问答助手，你必须按指定的 JSON 格式输出结果。"

    user_content = f"""请严格根据以下资料回答我的问题，并输出 JSON 对象。

【资料】
{context}

【强制规则】
1. 资料能回答时必须回答，禁止拒答。
2. 资料完全无法回答时，answer 字段输出：“{REFUSAL}”，used 字段输出空列表 []。
3. 禁止使用资料以外的知识。
4. 不要在输出中包含 ```json 等 Markdown 符号，直接输出大括号 {{ 开头。

【JSON 格式要求】
{{
  "answer": "你的回答内容，引用资料时请在句末加上 [编号]。",
  "used": [1, 2]  // 实际参考的资料编号列表
}}

【示例1：资料能回答】
问题：苹果是什么颜色？
输出：{{"answer": "苹果是红色的[1]。", "used": [1]}}

【示例2：资料不能回答】
问题：香蕉是什么颜色？
输出：{{"answer": "根据现有资料，无法确定。", "used": []}}

问题：{query}
输出："""

    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    # 3. 生成
    t3 = time.perf_counter()
    raw_answer = generate_text(msgs,max_tokens=300,temperature=0.1)
    t4 = time.perf_counter()
    timing["generate_ms"] = (t4 - t3) * 1000

    # 4. 解析与校验
    answer = raw_answer
    intercepts = []
    verified = False
    used_ids = []
    
    # 计算分数（用于低分兜底）
    top_score = results[0].get("vec_score", results[0]["score"]) if results else 0.0

    try:
        # 正则抠出 {} 之间的内容，防止模型前面多嘴
        match = re.search(r'\{.*\}', raw_answer, re.DOTALL)#re.DOTALL：默认情况下 . 不匹配换行符，但模型输出的 JSON 经常会跨行。加上它，. 才能跨越换行匹配。
        if not match:
            raise ValueError("未找到 JSON 结构")
            
        data = json.loads(match.group())
        answer = data.get("answer", "")
        used_ids = data.get("used", [])
        
        # 开始四步校验
        is_json_valid = True
        
        # 校验 A：used_ids 越界
        for uid in used_ids:
            if uid < 1 or uid > len(results):
                is_json_valid = False
                intercepts.append("json_fake_used")
                break
                
        # 校验 B：有答案但 used_ids 为空
        if "无法确定" not in answer and not used_ids:
            is_json_valid = False
            intercepts.append("json_no_used")
            
        # 校验 C：数字/实体级 Groundedness 校验（调用 verify.py）
        unsupported_notes = [] # 初始化一个空列表，用来记录被抓住的幻觉数字
        if is_json_valid and "无法确定" not in answer:
            # 检查 answer 里的数字，是否都能在 used_ids 对应的原文里找到
            unsupported_notes = check_groundedness(answer, used_ids, results)
            if unsupported_notes:
                is_json_valid = False # 一旦发现幻觉数字，校验失败
                intercepts.append("ungrounded_numbers")

        verified = is_json_valid
        
    except Exception as e:
        intercepts.append(f"json_parse_error")
        answer = raw_answer  # 解析失败，降级走纯文本拦截

    # 🔥 3. 原有兜底逻辑（仅当 JSON 校验失败时触发）
    if not verified:
        # 兜底 1：低分强制拒答
        if len(results) == 0 or top_score < 0.5:
            if "无法确定" not in answer:
                answer = "（系统拦截：检索置信度极低）" + REFUSAL
                intercepts.append("low_score")


    t5 = time.perf_counter()
    timing["verify_ms"] = (t5 - t4) * 1000
    timing["total_ms"] = (t5 - t_start) * 1000

    info = {
        "refused": "无法确定" in answer,
        "intercepts": intercepts,
        "verified": verified,  # 🔥 新增：是否通过结构化校验
        "used_ids": used_ids,  # 🔥 新增：模型自报使用的段落
        "citations": [int(c) for c in re.findall(r"\[(\d+)\]", answer)],
        "top_score": float(top_score),
        "raw_answer": raw_answer,
        "rewritten_query":rewritten,
        "timing":timing,
    }
    
    return answer, results, info

if __name__ == "__main__":
    question = "专家系统为什么会崩溃？"
    ans, sources, info = ask_rag(question)

    print(f"\n👤 提问: {question}")
    print(f"🤖 回答: {ans}")
    print(f"\n标记: {info}")
