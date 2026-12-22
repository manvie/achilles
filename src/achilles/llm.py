"""A thin, swappable wrapper around the language model.

Every model call in Achilles goes through `LLM.structured`, which returns a validated Pydantic
object. Code never parses free text from a model. The Anthropic implementation is the only one
today; another provider only needs a class with the same method.

Models are chosen per job in env vars, so a cheaper model can be tried without code changes:
    ACHILLES_MODEL_FAST   extraction, triage, scout steps      (default claude-haiku-5-5)
    ACHILLES_MODEL_SMART  judgement and writing                (default claude-sonnet-5-5)
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

from achilles.config import env

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# USD per million tokens (input, output), standard API rates. Used for cost tracking only.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
# Haiku 5.5 bills a whole request at 5x once the prompt passes 100K tokens. Stay well under it.
MAX_PROMPT_CHARS = 250_000  # roughly 60K tokens


def model_for(role: str) -> str:
    if role == "smart":
        return env("ACHILLES_MODEL_SMART", "claude-sonnet-5-5")
    return env("ACHILLES_MODEL_FAST", "claude-haiku-5-5")


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICES.get(self.model, (0.0, 0.0))
        return (self.input_tokens * p_in + self.output_tokens * p_out) / 1_000_000

    def as_dict(self) -> dict:
        return {"model": self.model, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6)}


class LLM(Protocol):
    def structured(self, *, system: str, prompt: str, schema: type[T],
                   role: str = "fast", max_tokens: int = 8000) -> tuple[T, Usage]: ...


def inline_schema(schema: dict) -> dict:
    """Resolve $ref/$defs so the JSON schema is self-contained (simplest for tool definitions)."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                target = defs[node["$ref"].split("/")[-1]]
                return walk(copy.deepcopy(target))
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


class AnthropicLLM:
    """Structured output via a forced tool call: the model must fill in the schema."""

    def __init__(self, api_key: str | None = None):
        import anthropic  # imported here so offline tests never need it

        self.client = anthropic.Anthropic(api_key=api_key or env("ANTHROPIC_API_KEY"))

    def structured(self, *, system: str, prompt: str, schema: type[T],
                   role: str = "fast", max_tokens: int = 8000) -> tuple[T, Usage]:
        if len(system) + len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt too long ({len(prompt):,} chars); split the input")
        model = model_for(role)
        tool = {"name": "submit", "description": f"Submit the result as {schema.__name__}.",
                "input_schema": inline_schema(schema.model_json_schema())}
        resp = self.client.messages.create(
            model=model, max_tokens=max_tokens, system=system, tools=[tool],
            tool_choice={"type": "tool", "name": "submit"},
            messages=[{"role": "user", "content": prompt}],
        )
        block = next(b for b in resp.content if b.type == "tool_use")
        usage = Usage(model, resp.usage.input_tokens, resp.usage.output_tokens)
        log.info("llm %s: %d in / %d out tokens, $%.4f", model, usage.input_tokens,
                 usage.output_tokens, usage.cost_usd)
        return schema.model_validate(block.input), usage


class FakeLLM:
    """For tests: returns canned objects in order and records the prompts it was sent."""

    def __init__(self, *responses: BaseModel | dict):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def structured(self, *, system: str, prompt: str, schema: type[T],
                   role: str = "fast", max_tokens: int = 8000) -> tuple[T, Usage]:
        self.prompts.append(prompt)
        r = self.responses.pop(0)
        obj = r if isinstance(r, schema) else schema.model_validate(
            r if isinstance(r, dict) else json.loads(r.model_dump_json()))
        return obj, Usage("fake", len(prompt) // 4, 100)
