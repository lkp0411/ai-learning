"""命令行入口：像 git 一样直接在终端提问。

用法：
    python cli.py "专家系统为什么会崩溃？"
    python cli.py "十五五规划关于新能源是怎么说的？" --top_k 5 --rerank
"""
import argparse
import sys

from answer import ask_rag


def main():
    parser = argparse.ArgumentParser(description="RAG 本地知识库问答助手")
    parser.add_argument("question", type=str, help="你要问的问题，请用双引号括起来")
    parser.add_argument("--top_k", type=int, default=3, help="检索的段落数量（默认 3）")
    parser.add_argument("--rerank", action="store_true", help="开启 bge-reranker 精排（更准、更慢）")
    args = parser.parse_args()

    print("正在检索并生成答案，请稍候...\n")
    answer, sources, info = ask_rag(args.question, top_k=args.top_k, use_rerank=args.rerank)

    print("=" * 50)
    print(f"👤 你的问题: {args.question}")
    print(f"🤖 回答:\n{answer}")
    print("=" * 50)

    if info["refused"]:
        print("ℹ️  本题被判定为「资料中无答案」，已拒答。")
    elif info["intercepts"]:
        print(f"⚠️  触发代码拦截: {', '.join(info['intercepts'])}")

    # 溯源引用（RAG 的灵魂）
    if sources:
        print("\n📚 参考资料出处：")
        for i, s in enumerate(sources):
            print(f"[{i + 1}] 来源文件: {s['source']} (块编号: {s['chunk_id']}, 相似度 {s['score']:.3f})")
            preview = s["text"].replace("\n", " ")[:50]
            print(f"    原文预览: {preview}...\n")
    else:
        print("\n⚠️ 未检索到相关参考资料。")

    # 终端里方便脚本判断：有答案返回 0，拒答返回 2
    return 2 if info["refused"] else 0


if __name__ == "__main__":
    sys.exit(main())
