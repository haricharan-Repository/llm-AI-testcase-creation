"""Core logic: talk to a local Ollama server and produce Gherkin/BDD output.

Two generation pipelines are exposed:

- generate_gherkin / generate_gherkin_stream — quick mode, one LLM call,
  targets a scenario count.
- analyze_requirement + generate_gherkin_from_analysis (and the combined
  generate_gherkin_deep / generate_gherkin_deep_stream) — deep coverage mode,
  two LLM calls. The first extracts a requirements checklist (rules,
  boundaries, edge-case categories); the second is instructed to cover every
  applicable item on that checklist, with no scenario-count cap.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Iterator

import ollama

from prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    DEEP_GHERKIN_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_analysis_prompt,
    build_deep_gherkin_prompt,
    build_user_prompt,
)

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

_FEATURE_LINE = re.compile(r"^\s*Feature:", re.IGNORECASE | re.MULTILINE)
_CODE_FENCE = re.compile(r"^```(?:gherkin)?\s*|\s*```$", re.MULTILINE)


@dataclass
class OllamaStatus:
    reachable: bool
    models: list[str]
    error: str | None = None


def get_client() -> ollama.Client:
    return ollama.Client(host=DEFAULT_HOST)


def check_ollama() -> OllamaStatus:
    """Check whether Ollama is running locally and list available models."""
    try:
        client = get_client()
        response = client.list()
        models = sorted(m.get("model") or m.get("name", "") for m in response.get("models", []))
        models = [m for m in models if m]
        return OllamaStatus(reachable=True, models=models)
    except Exception as exc:  # noqa: BLE001 - surface any connection error to the UI
        return OllamaStatus(reachable=False, models=[], error=str(exc))


_SCENARIO_HEADER = re.compile(r"^\s*Scenario(?: Outline)?:", re.MULTILINE)
_SCENARIO_OUTLINE_HEADER = re.compile(r"^(\s*)Scenario Outline:")
_EXAMPLES_HEADER = re.compile(r"^\s*Examples:", re.MULTILINE)


def _fix_outlines_without_examples(text: str) -> str:
    """Downgrade `Scenario Outline:` blocks with no `Examples:` table to plain `Scenario:`.

    A Scenario Outline without an Examples table is invalid Gherkin (parsers reject
    it). Smaller/weaker models sometimes emit this — since we can't safely invent a
    real Examples table on their behalf, the correct, deterministic fix is to relabel
    the block as an ordinary Scenario. The steps themselves remain valid; they're just
    no longer (falsely) presented as parameterized.
    """
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if _SCENARIO_HEADER.match(line)]
    starts.append(len(lines))
    for idx in range(len(starts) - 1):
        start, end = starts[idx], starts[idx + 1]
        header = lines[start]
        if _SCENARIO_OUTLINE_HEADER.match(header) and not any(
            _EXAMPLES_HEADER.match(l) for l in lines[start + 1 : end]
        ):
            lines[start] = _SCENARIO_OUTLINE_HEADER.sub(r"\1Scenario:", header, count=1)
    return "\n".join(lines)


_PLACEHOLDER = re.compile(r"<(\w+)>")


def _strip_placeholders_in_plain_scenarios(text: str) -> str:
    """Remove `<placeholder>` syntax from steps inside plain `Scenario:` blocks.

    Angle-bracket placeholders are only meaningful inside a `Scenario Outline:` with
    a matching `Examples:` table. A plain `Scenario:` has nowhere for the placeholder
    to be bound, so the literal text `<email>` would appear verbatim to anyone
    reading or running it. Stripping the brackets turns it into plain (if slightly
    generic) text instead of dangling, meaningless syntax. Must run after
    `_fix_outlines_without_examples`, so downgraded Outlines are covered too.
    """
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if _SCENARIO_HEADER.match(line)]
    starts.append(len(lines))
    for idx in range(len(starts) - 1):
        start, end = starts[idx], starts[idx + 1]
        if _SCENARIO_OUTLINE_HEADER.match(lines[start]):
            continue  # real Outline with Examples — placeholders are legitimate here
        for i in range(start, end):
            if _PLACEHOLDER.search(lines[i]):
                lines[i] = _PLACEHOLDER.sub(r"\1", lines[i])
    return "\n".join(lines)


_FEATURE_ANYWHERE = re.compile(r"^\s*Feature:.*$\n?", re.MULTILINE)


def _drop_duplicate_feature_lines(text: str) -> str:
    """Keep only the first `Feature:` line; a .feature file may have exactly one.

    Under load, weaker models sometimes restart the whole document mid-generation,
    re-emitting "Feature: ..." inside later scenarios. That's invalid Gherkin — a
    parser accepts only one Feature declaration, at the top of the file. Dropping
    the extras is a safe, deterministic fix; it doesn't try to repair whatever
    else went wrong nearby, only removes the one guaranteed-illegal element.
    """
    first = _FEATURE_LINE.search(text)
    if not first:
        return text
    head, tail = text[: first.end()], text[first.end() :]
    tail = _FEATURE_ANYWHERE.sub("", tail)
    return head + tail


def clean_gherkin(text: str) -> str:
    """Strip markdown code fences / stray commentary, and fix known model defects.

    Public so callers that consume the *_stream() generators (which yield raw,
    unprocessed chunks) can run this once on the fully-collected text.
    """
    text = _CODE_FENCE.sub("", text).strip()
    # Some models wrap keyword lines in markdown bold ("**Feature: X**"). Gherkin
    # keywords are never legitimately preceded/followed by "**", and stripping it
    # blindly is safe — it also has to happen before the regexes below, which match
    # keywords at the start of a line and would otherwise silently miss "**Feature:".
    text = text.replace("**", "")
    match = _FEATURE_LINE.search(text)
    if match:
        text = text[match.start():]
    text = _drop_duplicate_feature_lines(text)
    text = _fix_outlines_without_examples(text)
    text = _strip_placeholders_in_plain_scenarios(text)
    return text.strip() + "\n"


def _chat(client: ollama.Client, model: str, system_prompt: str, user_prompt: str, temperature: float):
    return client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": temperature},
        think=False,  # skip extended reasoning on models that support it (e.g. qwen3) — pure latency for this task
    )


def _chat_stream(client: ollama.Client, model: str, system_prompt: str, user_prompt: str, temperature: float):
    return client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": temperature},
        think=False,
        stream=True,
    )


# ---------------------------------------------------------------------------
# Quick mode
# ---------------------------------------------------------------------------


def generate_gherkin(
    requirement: str,
    model: str = DEFAULT_MODEL,
    num_scenarios: int = 3,
    include_edge_cases: bool = True,
) -> str:
    """Generate Gherkin/BDD test cases for a requirement (non-streaming)."""
    client = get_client()
    user_prompt = build_user_prompt(requirement, num_scenarios, include_edge_cases)
    response = _chat(client, model, SYSTEM_PROMPT, user_prompt, temperature=0.2)
    return clean_gherkin(response["message"]["content"])


def generate_gherkin_stream(
    requirement: str,
    model: str = DEFAULT_MODEL,
    num_scenarios: int = 3,
    include_edge_cases: bool = True,
) -> Iterator[str]:
    """Generate Gherkin/BDD test cases, yielding raw chunks as they arrive."""
    client = get_client()
    user_prompt = build_user_prompt(requirement, num_scenarios, include_edge_cases)
    stream = _chat_stream(client, model, SYSTEM_PROMPT, user_prompt, temperature=0.2)
    for chunk in stream:
        piece = chunk.get("message", {}).get("content", "")
        if piece:
            yield piece


# ---------------------------------------------------------------------------
# Deep coverage mode
# ---------------------------------------------------------------------------


def analyze_requirement(requirement: str, model: str = DEFAULT_MODEL) -> str:
    """Pass 1: extract rules, boundaries, and edge-case categories from the requirement."""
    client = get_client()
    user_prompt = build_analysis_prompt(requirement)
    response = _chat(client, model, ANALYSIS_SYSTEM_PROMPT, user_prompt, temperature=0.1)
    return response["message"]["content"].strip()


def generate_gherkin_from_analysis(
    requirement: str,
    analysis: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Pass 2: generate Gherkin covering every applicable item in the analysis (non-streaming)."""
    client = get_client()
    user_prompt = build_deep_gherkin_prompt(requirement, analysis)
    response = _chat(client, model, DEEP_GHERKIN_SYSTEM_PROMPT, user_prompt, temperature=0.2)
    return clean_gherkin(response["message"]["content"])


def generate_gherkin_from_analysis_stream(
    requirement: str,
    analysis: str,
    model: str = DEFAULT_MODEL,
) -> Iterator[str]:
    """Pass 2: generate Gherkin covering every applicable item in the analysis, streamed."""
    client = get_client()
    user_prompt = build_deep_gherkin_prompt(requirement, analysis)
    stream = _chat_stream(client, model, DEEP_GHERKIN_SYSTEM_PROMPT, user_prompt, temperature=0.2)
    for chunk in stream:
        piece = chunk.get("message", {}).get("content", "")
        if piece:
            yield piece


def generate_gherkin_deep(requirement: str, model: str = DEFAULT_MODEL) -> tuple[str, str]:
    """Run both passes and return (analysis, gherkin)."""
    analysis = analyze_requirement(requirement, model=model)
    gherkin = generate_gherkin_from_analysis(requirement, analysis, model=model)
    return analysis, gherkin


def feature_filename(requirement: str) -> str:
    """Derive a filesystem-friendly .feature filename from the requirement text."""
    words = re.findall(r"[A-Za-z0-9]+", requirement)[:6]
    slug = "_".join(w.lower() for w in words) or "requirement"
    return f"{slug}.feature"
