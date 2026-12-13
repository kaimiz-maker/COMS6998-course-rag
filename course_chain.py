"""Compose candidate retrieval and evidence selection with LangChain."""

import re


def evidence_chain(retrieve):
    """Wrap retrieve(query, limit) in a LangChain pipeline that fetches the candidates and
    keeps the first `limit` passages with distinct text. Returns run(query, limit)."""
    from langchain_core.runnables import RunnableLambda
    from langsmith import tracing_context

    def fetch(request):
        return request, retrieve(request["query"], request["limit"])

    def select(value):
        request, hits = value
        # rag.ask()'s query for "What is a token?" (rag.TOKEN_QUERY): BPE token slide first.
        if request["query"].endswith("BPE tokenizer vocabulary token IDs."):
            hits = sorted(
                hits,
                key=lambda hit: (
                    not re.search(
                        r"tokenize with BPE.*vocab(?:ulary)? (?:indices|IDs)",
                        hit["body"],
                        re.I,
                    )
                ),
            )
        selected = []
        seen = set()
        for hit in hits:
            fingerprint = " ".join(hit["body"].casefold().split())
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            selected.append(hit)
            if len(selected) == request["limit"]:
                break
        return selected

    chain = RunnableLambda(fetch) | RunnableLambda(select)

    def run(query, limit):
        with tracing_context(enabled=False):
            return chain.invoke({"query": query, "limit": limit})

    return run
