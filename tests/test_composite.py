"""CompositeBackend gives Kedi's model span to each backend that has none of its own."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from kedi.telemetry import NoOpTelemetryBackend

from kedi_autobench.backend import CompositeBackend


class _Backend:
    def __init__(self, owners: Mapping[str, frozenset[str]]) -> None:
        self.owners = owners
        self.spans: list[str] = []

    @contextmanager
    def start_span(self, *, operation: str, **_: Any) -> Generator[Any, None, None]:
        self.spans.append(operation)
        yield NoOpTelemetryBackend().current_span()

    def owns_native_spans(self, adapter_shortname: str, operation: str) -> bool:
        return operation in self.owners.get(adapter_shortname, frozenset())


OTEL_LANGCHAIN = {"langchain": frozenset({"chat", "direct_chat"})}
PYDANTIC = {"pydantic": frozenset({"run_agent", "chat", "call_tool"})}


def _chat(composite: CompositeBackend, adapter: str, mode: str | None) -> None:
    attributes: dict[str, Any] = {"kedi.adapter.name": adapter}
    if mode is not None:
        attributes["kedi.agent.call.mode"] = mode
    with composite.start_span(
        scope="agent",
        name="chat",
        operation="chat",
        kind="client",
        level="lifecycle",
        attributes=attributes,
    ):
        pass


@pytest.mark.parametrize(
    ("mode", "key"), [("agent", "chat"), ("direct", "direct_chat"), (None, "chat")]
)
def test_a_model_span_one_backend_owns_goes_to_the_other(mode: str | None, key: str) -> None:
    otel, autobench = _Backend(OTEL_LANGCHAIN), _Backend({})
    composite = CompositeBackend(otel, autobench)  # type: ignore[arg-type]
    # Autobench has no LangChain instrumentor, so Kedi must open the span.
    assert composite.owns_native_spans("langchain", key) is False
    _chat(composite, "langchain", mode)
    assert otel.spans == [] and autobench.spans == ["chat"]


def test_a_model_span_every_backend_owns_is_not_opened() -> None:
    composite = CompositeBackend(_Backend(PYDANTIC), _Backend(PYDANTIC))  # type: ignore[arg-type]
    assert composite.owns_native_spans("pydantic", "chat") is True


def test_a_model_span_nobody_owns_goes_to_both() -> None:
    otel, autobench = _Backend({}), _Backend({})
    composite = CompositeBackend(otel, autobench)  # type: ignore[arg-type]
    assert composite.owns_native_spans("langchain", "chat") is False
    _chat(composite, "langchain", "agent")
    assert otel.spans == ["chat"] and autobench.spans == ["chat"]


def test_alone_autobench_decides() -> None:
    autobench = _Backend(PYDANTIC)
    composite = CompositeBackend(NoOpTelemetryBackend(), autobench)  # type: ignore[arg-type]
    assert composite.owns_native_spans("pydantic", "chat") is True
    assert composite.owns_native_spans("langchain", "chat") is False


def test_other_operations_keep_either_owner() -> None:
    composite = CompositeBackend(_Backend(PYDANTIC), _Backend({}))  # type: ignore[arg-type]
    assert composite.owns_native_spans("pydantic", "run_agent") is True
    assert composite.owns_native_spans("pydantic", "call_tool") is True
