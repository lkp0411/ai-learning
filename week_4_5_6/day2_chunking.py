import re

def chunk(text,size=200,overlap=50,mode="fixed"):
    """
    核心切分函数
    :param text: 原始长文本
    :param size: 固定长度切分时的块大小
    :param overlap: 固定长度切分时的重叠字符数
    :param mode: 切分模式 ('fixed', 'paragraph', 'heading')
    :return: 一个列表，里面是切好的文本块
    """
    chunks = []

    if mode == "fixed":
        # 🔥 模式 1：固定长度切分
        # 提示：用一个 while 循环，每次取 text[start:start+size]
        # 然后 start 往后移动 size - overlap
        start = 0
        while start < len(text):
            chunks.append(text[start:start+size])
            start += (size - overlap)

    elif mode == "paragraph":
        # 🔥 模式 2：按段落切分
        # 提示：用 text.split('\n\n')，然后过滤掉空字符串
        raw_paras = text.split('\n\n')
        """
        text.split('\n\n')：.split() 就是“劈开”的意思。'\n\n' 代表两个换行符（也就是在 Word 里按两次回车，表示段落之间的空行）。
        这行代码的意思是：“只要遇到空行，就把文章劈开，变成一个列表。”
        """
        for p in raw_paras:
            if p.strip():#if p.strip() 的意思就是：“如果去掉空格后还有字（不是空段落），才把它装进箱子。”
                chunks.append(p.strip())

    elif mode == "heading":
        # 🔥 模式 3：按标题切分（进阶）
        # 提示：用正则 re.split 匹配 '\n## ' 或者 '\n# '
        # 这样切出来的段落，自带标题，语义最完整
        parts = re.split(r'\n(?=#{1,6}\s)',text)
        for p in parts:
            if p.strip():
                chunks.append(p.strip())

    return chunks

if __name__ == "__main__":
    with open("docs/test.md","r",encoding="utf-8") as f:
        text = f.read()


    # 测试三种模式
    for m in ["fixed","paragraph","heading"]:
        chunks = chunk(text,size=150,overlap=30,mode=m)
        print(f"\n=========== 模式: {m} ===========")
        print(f"总块数: {len(chunks)}")

        lengths = [len(c) for c in chunks]
        if lengths:
            print(f"平均长度: {sum(lengths)/len(lengths):.1f} 字")
            print(f"最长/最短: {max(lengths)} / {min(lengths)} 字")

        # 打印前两个块，看看长什么样
        for i, c in enumerate(chunks[:2]):
            print(f"--- 块 {i+1} ---\n{c}\n")