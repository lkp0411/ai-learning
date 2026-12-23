import torch

def rewrite_query(history, current_query, tok, model):
    if not history:
        return current_query

    history_text = ""
    for msg in history[-4:]:
        role = "用户" if msg["role"] == "user" else "助手"
        history_text += f"{role}:{msg['content']}\n"

    system_prompt = (
        "你是一个查询改写助手。请结合历史对话，把用户最新提问中的代词"
        "（它、这个、那个、上面说的等）替换成历史里提到的具体实体，"
        "输出一个不依赖上下文就能看懂的完整问题。只输出这一句问题，不要解释。"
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
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=60,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )

    rewritten = tok.decode(
        out[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    ).strip()

    # 清理模型可能多说的前缀
    for prefix in ["改写结果：", "改写后的问题：", "问题："]:
        if rewritten.startswith(prefix):
            rewritten = rewritten[len(prefix):].strip()

    # 如果还是空的，兜底返回原句
    return rewritten if rewritten else current_query