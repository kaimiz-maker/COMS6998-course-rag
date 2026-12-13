"""Plug-in registries: config dict -> component.

A spec is a dict with a "type" key naming a registered class; the remaining
keys are that class's constructor arguments. Nested components (a hybrid's
children, a dense retriever's embedder) are specs too, so a whole retriever is
described by one JSON-serializable dict.
"""

from __future__ import annotations

from typing import Any


class Registry:
    """Maps type names to the classes of one component family (retrievers, LLMs, ...)."""

    def __init__(self, kind: str):
        self.kind = kind
        self._classes: dict[str, type] = {}

    def register(self, name: str):
        """Class decorator that registers the class under `name` and sets its type_name."""

        def decorator(cls):
            existing = self._classes.get(name)
            if existing is not None and existing is not cls:
                raise ValueError(
                    f"{self.kind} type {name!r} is already registered by {existing.__name__}"
                )
            cls.type_name = name
            self._classes[name] = cls
            return cls

        return decorator

    def create(self, spec: dict[str, Any] | Any):
        """Build a component from a spec. An already-built component passes through."""
        if not isinstance(spec, dict):
            return spec
        spec = dict(spec)
        name = spec.pop("type", None)
        cls = self._classes.get(name)
        if cls is None:
            raise ValueError(
                f"Unknown {self.kind} type {name!r}. Registered: {', '.join(self.names())}"
            )
        return cls.from_spec(spec) if hasattr(cls, "from_spec") else cls(**spec)

    def names(self) -> list[str]:
        """The registered type names, sorted."""
        return sorted(self._classes)


RETRIEVERS = Registry("retriever")
EMBEDDERS = Registry("embedder")
RERANKERS = Registry("reranker")
LLMS = Registry("llm")
