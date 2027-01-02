"""week_8/cli.py — 命令行入口。

用法:
    python cli.py "2025年新能源汽车出口量占产量比例是多少？"
    python cli.py "你好"                     # 直接答，不调工具
    python cli.py --verbose "问题"           # 打印每一步
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from agent import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", help="用户问题")
    ap.add_argument("--verbose", "-v", action="store_true", help="打印每一步")
    ap.add_argument("--save", help="把完整 trace 存到 json 文件")
    args = ap.parse_args()

    print(f"👤 用户：{args.question}\n")

    result = run(args.question, verbose=args.verbose)

    print(f"\n🤖 最终回答：{result['answer']}")
    print(f"\n📊 steps={result['steps']}  elapsed={result['elapsed_ms']}ms  reason={result['stopped_reason']}")

    if args.save:
        Path(args.save).write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"💾 trace 已保存到 {args.save}")


if __name__ == "__main__":
    main()