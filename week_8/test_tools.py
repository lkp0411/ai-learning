"""test_tools.py — 三个工具的单元测试。"""
import json

from tools import run_tool, TOOLS_SCHEMA


def _parse(s: str):
    return json.loads(s)


def test_schema_serializable():
    s = json.dumps(TOOLS_SCHEMA, ensure_ascii=False)
    assert "search_docs" in s
    assert "calculator" in s


def test_calculator_basic():
    r = _parse(run_tool("calculator", {"expression": "1 + 2 * 3"}))
    assert r["ok"] is True and r["result"] == 7

    r = _parse(run_tool("calculator", {"expression": "(1387.5 / 1662.6) * 100"}))
    assert r["ok"] is True and 83 < r["result"] < 84


def test_calculator_reject_code():
    for evil in [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "1 if True else 2",
        "abs(-1)",
    ]:
        r = _parse(run_tool("calculator", {"expression": evil}))
        assert r["ok"] is False, f"应该拒绝: {evil}"


def test_calculator_pow_dos():
    r = _parse(run_tool("calculator", {"expression": "9**9**9"}))
    assert r["ok"] is False

    r = _parse(run_tool("calculator", {"expression": "2**10"}))
    assert r["ok"] is True and r["result"] == 1024


def test_calculator_div_zero():
    r = _parse(run_tool("calculator", {"expression": "1 / 0"}))
    assert r["ok"] is False
    assert "除零" in r["error"]


def test_read_doc_path_traversal():
    for bad in ["../retrieve.py", "../../etc/passwd", "subdir/../../secret.md"]:
        r = _parse(run_tool("read_doc", {"source": bad}))
        assert r["ok"] is False, f"应该拒绝: {bad}"


def test_read_doc_only_md():
    r = _parse(run_tool("read_doc", {"source": "faiss.index"}))
    assert r["ok"] is False


def test_read_doc_ok():
    # 找一个 docs/ 下真实存在的 .md
    from tools import DOCS_DIR
    mds = list(DOCS_DIR.glob("*.md"))
    if not mds:
        print("跳过：docs/ 下没有 .md")
        return
    name = mds[0].name
    r = _parse(run_tool("read_doc", {"source": name, "start_line": 1, "end_line": 10}))
    assert r["ok"] is True
    assert r["source"] == name
    assert len(r["text"]) > 0


def test_search_docs():
    r = _parse(run_tool("search_docs", {"query": "专家系统为什么会崩溃", "top_k": 3}))
    assert r["ok"] is True
    assert r["hits"] >= 1
    assert len(r["snippets"]) <= 3
    # 每个 snippet 有 source/chunk_id/text
    for s in r["snippets"]:
        assert "source" in s and "text" in s


def test_unknown_tool():
    r = _parse(run_tool("nonexistent", {}))
    assert r["ok"] is False


if __name__ == "__main__":
    # 最简单的手动跑法（不依赖 pytest）
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"✅ {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"❌ {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")