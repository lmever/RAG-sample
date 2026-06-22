from rag.agent.tools import calculate, summarize_source, ALL_TOOLS, get_tools_by_name


def test_calculator_basic():
    assert calculate.invoke({"expression": "1280*0.85"}) == "1088.0"
    assert calculate.invoke({"expression": "(2+3)*4"}) == "20"


def test_calculator_rejects_unsafe():
    out = calculate.invoke({"expression": "__import__('os').system('echo hi')"})
    assert "计算失败" in out


def test_tool_registry():
    names = {t.name for t in ALL_TOOLS}
    assert {"retrieve_knowledge_base", "calculate", "summarize_source"} <= names
    assert get_tools_by_name()["calculate"] is calculate


def test_graph_compiles_with_tools():
    from rag.agent.graph import build_graph

    build_graph()  # should not raise; nodes include decompose + tool-enabled answer
