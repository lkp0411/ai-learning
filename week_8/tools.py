"""week_8/tools.py — 3 个工具的 JSON Schema 和执行器。

约定：
- 模型永不直接执行工具；只有 run_tool(name, args) 是执行入口。
- 所有工具返回字符串：成功 JSON / 失败 {"ok": false, "error": "..."}。
- 参数 args 已经过 json.loads，是 dict。
"""
import ast
import json
import operator
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=2)

# 把 week_4_5_6 加进 sys.path，才能 import retrieve
WEEK_4_5_6 = Path(__file__).resolve().parent.parent / "week_4_5_6"
sys.path.append(str(WEEK_4_5_6))

DOCS_DIR = WEEK_4_5_6 / "docs"

# ============ JSON Schema（给 LLM 看） ============

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "在本地知识库中检索相关片段。当用户问题涉及政策、统计数据、事实，且你不确定答案时调用。返回带编号的资料片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题，尽量简短"},
                    "top_k": {"type": "integer", "description": "返回片段数量，默认 5", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_doc",
            "description": "读取 docs/ 目录下某个 markdown 文件的一段行窗口。当检索返回的片段不够、需要看更多上下文时调用。只允许 docs/ 下的 .md 文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "文件名（如 中国新能源汽车产业发展情况2025.md）"},
                    "start_line": {"type": "integer", "description": "起始行，从 1 开始", "default": 1},
                    "end_line": {"type": "integer", "description": "结束行（含）", "default": 80},
                },
                "required": ["source"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，支持加减乘除、括号、百分比。涉及数字计算时调用。禁止执行任意代码。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 (1387.5 / 1662.6) * 100",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# ============ 执行入口 ============

def run_tool_with_timeout(name:str,args:dict,timeout:int = 30) -> str:
    """
    带超时的 run_tool。超时返回 error JSON，不阻塞主循环。

    注意：线程无法强杀，超时后后台线程仍会跑完，只是主线程不再等它。
    对 search_docs / read_doc / calculator 这三个工具足够（都不会卡死）。
    """
    future = _TOOL_EXECUTOR.submit(run_tool, name, args)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout:
        return json.dumps({"ok": False, "error": f"工具 {name} 执行超时（>{timeout}s）"}, ensure_ascii=False)


def _err(msg:str) -> str:
    return json.dumps({"ok": False, "error": msg}, ensure_ascii=False)

# ============ 工具 1：search_docs ============

def _search_docs(args:dict) -> str:
    query = args.get("query")
    if not query or not isinstance(query,str):
        return _err("search_docs 需要 query 参数（非空字符串）")

    top_k = args.get("top_k",5)
    try:
        top_k = int(top_k)
    except Exception:
        top_k = 5
    top_k = max(1,min(top_k,10))# 夹到 1~10

    from retrieve import retrieve  # 延迟 import：load 模型只在第一次调用时发生

    results = retrieve(query,top_k=top_k,use_rerank=False)

    snippets = []
    for i,r in enumerate(results,1):
        text = r["text"].replace("\n","").strip()
        if len(text) > 400:
            text = text[:400] + "..."
        snippets.append({
            "index": i,
            "source": r["source"],
            "chunk_id": r["chunk_id"],
            "score": round(float(r.get("score", 0)), 4),
            "text": text,
        })

    return json.dumps({
        "ok": True,
        "query": query,
        "hits": len(snippets),
        "snippets": snippets,
    }, ensure_ascii=False)

# ============ 工具 2：read_doc ============

def _read_doc(args: dict) -> str:
    source = args.get("source")
    if not source or not isinstance(source,str):
        return _err("read_doc 需要 source 参数（文件名）")

    # 1. 安全：解析路径，必须在 DOCS_DIR 内
    docs_root = DOCS_DIR.resolve()
    target = (docs_root / source).resolve()
    try:
        target.relative_to(docs_root) # 不在 docs 下会抛 ValueError
    except ValueError:
        return _err(f"路径越界，只允许 docs/ 下的文件: {source}")

    if target.suffix.lower() != ".md":
        return _err("只允许读取 .md 文件")

    if not target.is_file():
        return _err(f"文件不存在: {source}")

    # 2. 行窗口
    try:
        start = int(args.get("start_line",1))
        end = int(args.get("end_line",80))
    except Exception:
        return _err("start_line / end_line 必须是整数")

    start = max(1,start)
    end = max(start,end)
    if end - start + 1 > 100:
        end = start + 99  # 最多 100 行

    lines = target.read_text(encoding="utf-8").splitlines()
    total = len(lines)
    if start > total:
        return json.dumps({
            "ok": True, "source": source, "total_lines": total,
            "start_line": start, "end_line": total, "text": "",
            "note": f"start_line {start} 超出总行数 {total}"
        }, ensure_ascii=False)

    end = min(end,total)
    window = "\n".join(f"{i+1}:{lines[i]}" for i in range(start - 1,end))

    return json.dumps({
        "ok": True,
        "source": source,
        "total_lines": total,
        "start_line": start,
        "end_line": end,
        "text": window,
    }, ensure_ascii=False)

# ============ 工具 3：calculator ============
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_ALLOWED_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def _eval_node(node):
    """递归求值，只允许白名单节点。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        op = _ALLOWED_BINOPS.get(type(node.op))
        if not op:
            raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        # 防 DoS：次方过大
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or abs(left) > 1e6:
                raise ValueError("指数或底数过大")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_UNARY.get(type(node.op))
        if not op:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    raise ValueError(f"不支持的语法节点: {type(node).__name__}")


def _calculator(args: dict) -> str:
    expr = args.get("expression")
    if not expr or not isinstance(expr, str):
        return _err("calculator 需要 expression 参数")
    if len(expr) > 200:
        return _err("表达式过长（最多 200 字符）")

    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
        return json.dumps({
            "ok": True, "expression": expr, "result": value
        }, ensure_ascii=False)
    except ZeroDivisionError:
        return _err("除零错误")
    except SyntaxError:
        return _err("表达式语法错误")
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")

# ============ 总入口 ============

_HANDLERS = {
    "search_docs": _search_docs,
    "read_doc": _read_doc,
    "calculator": _calculator,
}


def run_tool(name: str, args: dict) -> str:
    """工具总入口：按 name 分发；未知工具/非法参数返回 error JSON。"""
    handler = _HANDLERS.get(name)
    if handler is None:
        return _err(f"未知工具: {name}")
    if not isinstance(args, dict):
        return _err("args 必须是 JSON 对象")
    return handler(args)


if __name__ == "__main__":
    # 简单冒烟
    print("Schema 工具数:", len(TOOLS_SCHEMA))
    print(run_tool_with_timeout("calculator", {"expression": "(1387.5 / 1662.6) * 100"}, timeout=5))
    print(run_tool_with_timeout("calculator", {"expression": "__import__('os').system('echo hi')"}, timeout=5))
    print(run_tool_with_timeout("read_doc", {"source": "../retrieve.py", "start_line": 1, "end_line": 5}, timeout=5))