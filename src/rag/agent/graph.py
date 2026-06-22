from __future__ import annotations

import yaml
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from rag.agent.llm_factory import get_chat_llm
from rag.agent.memory import get_checkpointer
from rag.agent.state import AgentState
from rag.agent.tools import GENERAL_TOOLS, get_tools_by_name, retrieve_chunks
from rag.config import ConfigLoader
from rag.retrieval.models import ScoredChunk


def build_graph(config: ConfigLoader | None = None):
    config = config or ConfigLoader()
    graph = StateGraph(AgentState)
    graph.add_node("rewrite_query", _rewrite_query)
    graph.add_node("decompose", _decompose)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("rerank", _rerank)
    graph.add_node("check_context", _check_context)
    graph.add_node("generate_answer", _generate_answer)
    graph.add_node("answer_no_context", _answer_no_context)
    graph.add_node("check_hallucination", _check_hallucination)

    graph.add_edge(START, "rewrite_query")
    graph.add_edge("rewrite_query", "decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "check_context")
    graph.add_conditional_edges(
        "check_context",
        lambda state: "generate" if state.get("context") else "no_context",
        {"generate": "generate_answer", "no_context": "answer_no_context"},
    )
    graph.add_edge("generate_answer", "check_hallucination")
    graph.add_edge("answer_no_context", END)
    graph.add_edge("check_hallucination", END)
    return graph.compile(checkpointer=get_checkpointer())


def ask(question: str, session_id: str = "default", config: ConfigLoader | None = None) -> dict:
    app = build_graph(config)
    result = app.invoke(
        {"messages": [HumanMessage(content=question)], "query": question, "session_id": session_id},
        config={"configurable": {"thread_id": session_id}},
    )
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "query": result.get("rewritten_query", question),
        "subqueries": result.get("subqueries", []),
    }


def _rewrite_query(state: AgentState) -> AgentState:
    config = ConfigLoader()
    messages = state.get("messages", [])
    query = state.get("query") or _last_human_text(messages)
    history = _format_history(messages[:-1], limit=int(config.get("agent.max_history_turns", 6)))
    if not history:
        return {"rewritten_query": query, "query": query}
    prompt = _load_prompt("query_rewrite.yaml").format(history=history, question=query)
    response = get_chat_llm().invoke([HumanMessage(content=prompt)])
    rewritten = response.content.strip() if isinstance(response.content, str) else query
    return {"rewritten_query": rewritten or query, "query": query}


def _decompose(state: AgentState) -> AgentState:
    config = ConfigLoader()
    query = state.get("rewritten_query") or state.get("query") or ""
    history = _format_history(state.get("messages", [])[:-1], limit=int(config.get("agent.max_history_turns", 6)))
    prompt = _load_prompt("decompose.yaml").format(history=history or "（无）", question=query)
    response = get_chat_llm().invoke([HumanMessage(content=prompt)])
    text = response.content if isinstance(response.content, str) else ""
    subs = [line.strip(" -•\t") for line in text.splitlines() if line.strip()]
    # 上限 4 个子问题；为空时退回主查询。
    subs = subs[:4] or [query]
    return {"subqueries": subs}


def _retrieve(state: AgentState) -> AgentState:
    config = ConfigLoader()
    top_k = int(config.get("retrieval.top_k", 8))
    subqueries = state.get("subqueries") or [state.get("rewritten_query") or state.get("query") or ""]
    merged: dict[str, ScoredChunk] = {}
    # 多子问题分别检索 + rerank，再按 chunk_id 去重合并。
    for sub in subqueries:
        for chunk in retrieve_chunks(sub, top_k=top_k):
            existing = merged.get(chunk.chunk_id)
            if existing is None or chunk.score > existing.score:
                merged[chunk.chunk_id] = chunk
    ordered = sorted(merged.values(), key=lambda c: c.score, reverse=True)
    return {"context": ordered[: max(top_k, 8)]}


def _rerank(state: AgentState) -> AgentState:
    # 检索阶段已按子问题各自 rerank；此处保留节点做整体截断占位。
    return {}


def _check_context(state: AgentState) -> AgentState:
    return {}


def _generate_answer(state: AgentState) -> AgentState:
    config = ConfigLoader()
    query = state.get("query") or ""
    context = _format_context(state.get("context", []), int(config.get("agent.context_max_chars", 12000)))
    prompt = _load_prompt("qa_prompt.yaml").format(question=query, context=context)
    system = SystemMessage(
        content=(
            "你是企业知识库问答助手。只依据提供的上下文回答，不要编造。"
            "如需数值计算可调用 calculate 工具，如需汇总某个来源文件可调用 summarize_source 工具。"
        )
    )
    messages: list[BaseMessage] = [system, HumanMessage(content=prompt)]
    answer = _run_with_tools(messages)
    sources = _sources(state.get("context", []))
    if sources and "来源" not in answer and "Sources" not in answer:
        answer = answer.rstrip() + "\n\nSources:\n" + "\n".join(
            f"[{idx}] {source.get('source')}" + (f" p.{source.get('page')}" if source.get("page") else "")
            for idx, source in enumerate(sources, start=1)
        )
    return {"answer": answer, "sources": sources, "messages": [AIMessage(content=answer)]}


def _run_with_tools(messages: list[BaseMessage], max_iters: int = 3) -> str:
    """让 LLM 自主决定是否调用通用工具（计算器/摘要），最多循环 max_iters 轮。"""
    tools_by_name = get_tools_by_name()
    try:
        llm = get_chat_llm().bind_tools(GENERAL_TOOLS)
    except (NotImplementedError, AttributeError):
        # 模型不支持工具调用时，降级为普通生成。
        response = get_chat_llm().invoke(messages)
        return response.content if isinstance(response.content, str) else str(response.content)

    for _ in range(max_iters):
        response = llm.invoke(messages)
        messages.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            return response.content if isinstance(response.content, str) else str(response.content)
        for call in tool_calls:
            tool = tools_by_name.get(call["name"])
            result = tool.invoke(call["args"]) if tool else f"未知工具：{call['name']}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    final = get_chat_llm().invoke(messages)
    return final.content if isinstance(final.content, str) else str(final.content)


def _answer_no_context(state: AgentState) -> AgentState:
    answer = "根据当前知识库资料无法确认。请补充相关 PDF/DOCX 文档后重新索引，或换一个更具体的问题。"
    return {"answer": answer, "sources": [], "messages": [AIMessage(content=answer)]}


def _check_hallucination(state: AgentState) -> AgentState:
    config = ConfigLoader()
    if not config.get("agent.hallucination_check", False):
        return {}
    context = _format_context(state.get("context", []), int(config.get("agent.context_max_chars", 12000)))
    prompt = _load_prompt("hallucination_check.yaml").format(
        question=state.get("query", ""),
        context=context,
        answer=state.get("answer", ""),
    )
    verdict = get_chat_llm().invoke([HumanMessage(content=prompt)]).content
    if isinstance(verdict, str) and verdict.strip().upper().startswith("NO"):
        answer = "根据当前检索到的资料，无法给出完全可靠的答案。请补充更明确的资料或问题。"
        return {"answer": answer, "messages": [AIMessage(content=answer)]}
    return {}


def _load_prompt(name: str) -> str:
    path = ConfigLoader().project_root / "prompts" / name
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload.get("template", "")


def _last_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _format_history(messages: list[BaseMessage], limit: int) -> str:
    tail = messages[-limit:]
    lines = []
    for message in tail:
        role = "用户" if isinstance(message, HumanMessage) else "助手"
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def _format_context(chunks: list[ScoredChunk], max_chars: int) -> str:
    parts = []
    used = 0
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page")
        header = f"[{idx}] 来源: {source}" + (f" p.{page}" if page else "")
        text = f"{header}\n{chunk.text}"
        if used + len(text) > max_chars:
            break
        parts.append(text)
        used += len(text)
    return "\n\n".join(parts)


def _sources(chunks: list[ScoredChunk]) -> list[dict]:
    seen = set()
    output = []
    for chunk in chunks:
        key = (chunk.metadata.get("source"), chunk.metadata.get("page"))
        if key in seen:
            continue
        seen.add(key)
        output.append({"source": key[0], "page": key[1], "chunk_id": chunk.chunk_id})
    return output
