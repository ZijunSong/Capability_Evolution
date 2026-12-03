"""Regression tests for the generation stopper's nested-JSON handling.

WebShop census post-mortem (2026-12-04, round-B doc iteration 16): the
complete-parse stop condition succeeded on the balanced INNER object of a
still-open OUTER object (pretty-printed JSON), truncating proposals mid-object
and poisoning the v1 probe's four-count with truncation noise.
"""

import pytest

from rsi.contracts.action import ActionParseError, has_unclosed_outer_object, parse_action
from rsi.providers.tiny_hf import generation_complete

COMPACT_TOOL_CALL = '{"type": "tool_call", "name": "search", "arguments": {"query": "sardine"}}'
COMPACT_FINISH = '{"type": "finish", "answer": null, "artifact_refs": []}'
# The exact shape from the v1 probe report (19/34 guided + 18/34 plain rows):
# pretty-printed, outer object never closed.
TRUNCATED_PRETTY = (
    '{\n  "type": "tool_call",\n  "name": "search",\n'
    '  "arguments": {\n    "query": "stone grey faux leather throw pillows"\n  }'
)
COMPLETE_PRETTY = TRUNCATED_PRETTY + "\n}"


def test_has_unclosed_outer_object_cases() -> None:
    assert has_unclosed_outer_object(TRUNCATED_PRETTY) is True
    assert has_unclosed_outer_object(COMPLETE_PRETTY) is False
    assert has_unclosed_outer_object(COMPACT_TOOL_CALL) is False
    assert has_unclosed_outer_object("no braces here") is False
    assert has_unclosed_outer_object("") is False
    # braces inside a string literal must not count
    assert has_unclosed_outer_object('{"q": "curly { brace"}') is False
    assert has_unclosed_outer_object('{"a": {"b": 1}}') is False


def test_generation_complete_compact_objects() -> None:
    assert generation_complete(COMPACT_TOOL_CALL) is True
    assert generation_complete(COMPACT_FINISH) is True


def test_generation_complete_does_not_stop_on_inner_object() -> None:
    # THE regression: extract_json_object alone succeeds on the inner
    # arguments object and stopped generation mid-outer-object.
    assert generation_complete(TRUNCATED_PRETTY) is False


def test_generation_complete_pretty_complete() -> None:
    assert generation_complete(COMPLETE_PRETTY) is True


def test_generation_complete_fenced_and_prose() -> None:
    assert generation_complete("```json\n" + COMPACT_TOOL_CALL + "\n```") is True
    assert generation_complete("let me search for that: " + COMPACT_TOOL_CALL) is True
    assert generation_complete("") is False
    assert generation_complete("still thinking...") is False


def test_parse_semantics_unchanged_truncated_still_invalid() -> None:
    # The stopper fix only changes WHEN generation stops; a truncated proposal
    # that reaches the parser must still be an error (inner-dict recovery
    # yields {"query": ...} -> unknown action type), NOT silently accepted.
    with pytest.raises(ActionParseError):
        parse_action(TRUNCATED_PRETTY)
    action = parse_action(COMPLETE_PRETTY)
    assert action.name == "search"
