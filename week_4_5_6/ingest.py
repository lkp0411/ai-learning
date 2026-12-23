import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from day2_chunking import chunk # 复用你昨天写的切分函数

# 1. 加载模型（注意路径）
model = SentenceTransformer("./models/bge-small-zh-v1.5")

def process_docs(docs_dir="docs",index_dir="index"):
    os.makedirs(index_dir,exist_ok=True)

    all_chunks=[]
    metadata=[]

    # 读取所有文档（sorted 保证每次构建顺序一致，chunk_id 才稳定可引用）
    for filename in sorted(os.listdir(docs_dir)):
        if filename.endswith(".md") or filename.endswith(".txt"):
            filepath = os.path.join(docs_dir,filename)
            with open(filepath,"r",encoding="utf-8") as f:
                text = f.read()

            # 用昨天的 heading 模式切分
            chunks = chunk(text,mode="heading")

            for i,c in enumerate(chunks):
                # 全局 chunk_id：跨文件连续编号，评测集里才能唯一定位
                metadata.append({
                    "source":filename,
                    "chunk_id":len(all_chunks),
                    "chunk_in_file":i,
                    "text":c,
                })
                all_chunks.append(c)

    print(f"共切分了 {len(all_chunks)} 个块。")

    # 2. 变成向量
    # ⚠️ BGE 模型对于短句检索，建议在文本前加一段指令
    # 但我们这里是长段落建库，可以直接 encode
    print("正在计算向量，请稍候...")
    embeddings = model.encode(all_chunks,convert_to_numpy=True)

    # 3. 🔥 关键：向量归一化
    # FAISS 计算的是内积（Inner Product, IP），只有先 L2 归一化，内积才等价于余弦相似度！
    faiss.normalize_L2(embeddings)

    # 4. 建立 FAISS 索引
    dimension = embeddings.shape[1]# bge-small 是 512 维
    index = faiss.IndexFlatIP(dimension)# IP 代表 Inner Product
    index.add(embeddings)

    # 5. 持久化保存
    faiss.write_index(index,os.path.join(index_dir,"faiss.index"))
    with open(os.path.join(index_dir,"metadata.jsonl"),"w",encoding="utf-8") as f:
        for m in metadata:
            f.write(json.dumps(m,ensure_ascii=False) + "\n")

    print(f"✅ 索引构建完成，共 {index.ntotal} 条向量。已保存至 {index_dir}/")

if __name__ == "__main__":
    process_docs()