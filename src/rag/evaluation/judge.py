from __future__ import annotations

from langchain_core.messages import HumanMessage

from rag.retrieval.models import ScoredChunk

_FAITHFULNESS_PROMPT = """你是严格的事实核查员。判断【答案】中的每个关键论断是否都能被【上下文】支持。
只输出一个词：YES（完全被支持）或 NO（存在上下文未支持的论断）。

问题：{question}

上下文：
{context}

答案：
{answer}

判断（只输出 YES 或 NO）："""


def judge_faithfulness(
    question: str,
    answer: str,
    context_chunks: list[ScoredChunk],
    llm=None,
) -> float:
    """LLM-as-judge：答案是否被检索上下文支持。返回 1.0 / 0.0。

    拒答（无上下文可答 / 明确表示资料不足）视为忠实，返回 1.0。
    """
    from rag.evaluation.metrics import is_refusal

    # 拒答本身不构成幻觉：明确说"资料不足/无法确认"是正确行为。
    if not context_chunks or is_refusal(answer):
        return 1.0
    if llm is None:
        from rag.agent.llm_factory import get_chat_llm

        llm = get_chat_llm()
    context = "\n\n".join(
        f"[{i}] {c.metadata.get('source', 'unknown')}: {c.text}"
        for i, c in enumerate(context_chunks, start=1)
    )
    prompt = _FAITHFULNESS_PROMPT.format(question=question, context=context, answer=answer)
    verdict = llm.invoke([HumanMessage(content=prompt)]).content
    text = verdict if isinstance(verdict, str) else str(verdict)
    return 1.0 if text.strip().upper().startswith("YES") else 0.0
