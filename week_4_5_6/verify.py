import re

def extract_numbers(text):
    """
    从文本中提取数字表达式（包括阿拉伯数字、中文数字、百分号、万亿单位）
    例如："十七%"、"261.5万辆"、"8,848"、"700万"
    """
    # 先去掉引用编号 [1][2] 这类方括号标记，否则编号会被当成数字误判为幻觉
    text = re.sub(r"\[\d+\]", "", text)

    # 先把千分位逗号去掉
    text = text.replace(",", "").replace("，", "")
    
    # 简单粗暴的正则：匹配连续的数字/小数点，以及后面的单位或百分号
    # 可以匹配 261.5万, 7%, 8848
    pattern = r'\d+(?:\.\d+)?(?:万|亿|%|米|万辆)?'#三块抓取
    numbers = re.findall(pattern,text)

    # 简单处理一下中文数字（比如 "十七%" 变 "17%"）
    # 真实工程中会用一个专门的库（如 cn2an），这里手写几个常见的
    cn_num_map = {"十": "10", "十七": "17", "七": "7", "三": "3"}
    for cn,num in cn_num_map.items():
        if f"{cn}%" in text:
            numbers.append(f"{num}%")

    return list(set(numbers))#去重

def check_groundedness(answer,used_ids,results):
    """
    🔥 核心校验：检查答案里的数字，是否都在 used 引用的原文里。
    """
    unsupported_notes = []

    # 1. 提取答案里的数字
    ans_numbers = extract_numbers(answer)
    if not ans_numbers:
        return unsupported_notes # 没数字就不用查了

    # 2. 把 used_ids 对应的原文全部拼起来
    used_texts = ""
    for uid in used_ids:
        if 1 <= uid <= len(results):
            used_texts += results[uid-1]['text']

    # 同样把原文里的千分位逗号去掉，方便匹配
    used_texts = used_texts.replace(",", "").replace("，", "")

    # 3. 逐个核对数字
    for num in ans_numbers:
        # 注意：模型可能把 "7%" 写成 "7", 所以做个相互包含的判断
        # 但这里为了防止误杀，我们严格一点：要求完整字符串出现在原文里
        if num not in used_texts:
            unsupported_notes.append(f"数字[{num}]在原文中找不到")

    return unsupported_notes