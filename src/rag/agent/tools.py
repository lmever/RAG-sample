from __future__ import annotations

import ast
import operator
from typing import Any

from langchain_core.tools import tool

from rag.config import ConfigLoader
from rag.rerank.reranker import Reranker
from rag.retrieval.hybrid_retriever import HybridRetriever

# ---------------------------------------------------------------------------
# 知识库检索工具
# ---------------------------------------------------------------------------

_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(ConfigLoader()).load()
    return _retriever


def retrieve_chunks(query: str, top_k: int | None = None):
    """返回 ScoredChunk 列表（供 graph 内部使用，保留 metadata）。"""
    config = ConfigLoader()
    top_k = top_k or int(config.get("retrieval.top_k", 8))
    chunks = _get_retriever().retrieve(query, top_k=top_k)
    return Reranker(config).rerank(query, chunks)


@tool
def retrieve_knowledge_base(query: str) -> str:
    """从企业知识库检索与问题最相关的文档片段。当需要依据资料回答事实性问题时使用。"""
    chunks = retrieve_chunks(query)
    if not chunks:
        return "知识库中未找到相关内容。"
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page")
        header = f"[{idx}] {source}" + (f" p.{page}" if page else "")
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 通用工具：安全计算器
# ---------------------------------------------------------------------------

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numeric constants allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


@tool
def calculate(expression: str) -> str:
    """计算一个算术表达式（支持 + - * / // % ** 和括号）。用于数值统计、占比、增长等计算。"""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return str(result)
    except Exception as exc:  # noqa: BLE001
        return f"计算失败：{exc}"


# ---------------------------------------------------------------------------
# 通用工具：文档摘要
# ---------------------------------------------------------------------------

@tool
def summarize_source(source: str) -> str:
    """汇总指定来源文件的关键内容。当用户想了解某个文档整体讲了什么时使用。参数为来源文件名或其片段。"""
    chunks = retrieve_chunks(source, top_k=12)
    matched = [c for c in chunks if source in (c.metadata.get("source") or "")]
    target = matched or chunks
    if not target:
        return f"未找到与 {source} 相关的内容。"
    joined = "\n".join(c.text for c in target[:8])
    return joined[:4000]


GENERAL_TOOLS = [calculate, summarize_source]
ALL_TOOLS = [retrieve_knowledge_base, calculate, summarize_source]


def get_tools_by_name() -> dict[str, Any]:
    return {t.name: t for t in ALL_TOOLS}
