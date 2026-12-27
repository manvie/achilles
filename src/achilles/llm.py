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
    input_tokens: int = 0          # uncached input
    output_tokens: int = 0
    cache_write: int = 0           # input tokens written to the prompt cache (1.25x)
    cache_read: int = 0            # input tokens read from the cache (0.1x)
    batch: bool = False            # Batch API: everything at half price

    @property
    def cost_usd(self) -> float:
        p_in, p_out = PRICES.get(self.model, (0.0, 0.0))
        cost = (self.input_tokens * p_in + self.cache_write * p_in * 1.25 + self.cache_read * p_in * 0.1
                + self.output_tokens * p_out) / 1_000_000
        return cost * (0.5 if self.batch else 1.0)

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.model, self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.cache_write + other.cache_write, self.cache_read + other.cache_read, self.batch)

    def as_dict(self) -> dict:
        return {"model": self.model, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cache_write": self.cache_write, "cache_read": self.cache_read, "batch": self.batch,
                "cost_usd": round(self.cost_usd, 6)}


def usage_from(model: str, u, batch: bool = False) -> Usage:
    return Usage(model, u.input_tokens or 0, u.output_tokens or 0,
                 getattr(u, "cache_creation_input_tokens", 0) or 0,
                 getattr(u, "cache_read_input_tokens", 0) or 0, batch)


class LLM(Protocol):
    def structured(self, *, system: str, prompt: str, schema: type[T], role: str = "fast",
                   max_tokens: int = 8000, cache_system: bool = False) -> tuple[T, Usage]: ...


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


# Models that reject a forced tool call (tool_choice "tool"/"any"). For these the tool is offered
# with tool_choice "auto" and the prompt asks for it; discovered at run time and remembered.
NO_FORCED_TOOL: set[str] = set()
TOOL_NUDGE = "\n\nReply only by calling the submit tool, with every required field filled in."


class AnthropicLLM:
    """Structured output via a tool call: the model fills in the schema.

    Most models are forced to call the tool. A few (Sonnet 5.5, for one) refuse forced calls; for
    those the tool is offered with tool_choice "auto" and the prompt asks for it.

    cache_system=True marks the system prompt for prompt caching: when many calls share the same
    long system prompt (instructions plus the evidence bank), later calls read it at a tenth of
    the price. Batches run many such calls at half price, with results within 24 hours.
    """

    def __init__(self, api_key: str | None = None):
        import anthropic  # imported here so offline tests never need it

        self.client = anthropic.Anthropic(api_key=api_key or env("ANTHROPIC_API_KEY"))

    def params(self, *, system: str, prompt: str, schema: type[BaseModel], role: str = "fast",
               max_tokens: int = 8000, cache_system: bool = False) -> dict:
        if len(system) + len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt too long ({len(prompt):,} chars); split the input")
        tool = {"name": "submit", "description": f"Submit the result as {schema.__name__}.",
                "input_schema": inline_schema(schema.model_json_schema())}
        sys_value = ([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
                     if cache_system else system)
        model = model_for(role)
        forced = model not in NO_FORCED_TOOL
        return {"model": model, "max_tokens": max_tokens, "system": sys_value, "tools": [tool],
                "tool_choice": {"type": "tool", "name": "submit"} if forced else {"type": "auto"},
                "messages": [{"role": "user", "content": prompt if forced else prompt + TOOL_NUDGE}]}

    def structured(self, *, system: str, prompt: str, schema: type[T], role: str = "fast",
                   max_tokens: int = 8000, cache_system: bool = False) -> tuple[T, Usage]:
        import anthropic

        def ask():
            p = self.params(system=system, prompt=prompt, schema=schema, role=role, max_tokens=max_tokens,
                            cache_system=cache_system)
            try:
                return p, self.client.messages.create(**p)
            except anthropic.BadRequestError as exc:
                if "tool_choice" not in str(exc) or p["model"] in NO_FORCED_TOOL:
                    raise
                log.info("%s refuses forced tool calls; asking instead", p["model"])
                NO_FORCED_TOOL.add(p["model"])
                return ask()

        p, resp = ask()
        block = next((b for b in resp.content if b.type == "tool_use"), None)
        if block is None:  # with tool_choice "auto" the model may answer in text: ask once more
            log.info("%s answered without the tool; asking again", p["model"])
            p, resp = ask()
            block = next((b for b in resp.content if b.type == "tool_use"), None)
            if block is None:
                raise ValueError(f"{p['model']} did not return a structured answer")
        usage = usage_from(p["model"], resp.usage)
        log.info("llm %s: %d in (+%d cached) / %d out tokens, $%.4f", p["model"], usage.input_tokens,
                 usage.cache_read, usage.output_tokens, usage.cost_usd)
        return schema.model_validate(block.input), usage

    # ---- Message Batches: half price, results usually within an hour ----

    def submit_batch(self, requests: list[tuple[str, dict]]) -> str:
        """requests: (custom_id, params from self.params). Returns the batch id."""
        batch = self.client.messages.batches.create(
            requests=[{"custom_id": cid, "params": p} for cid, p in requests])
        return batch.id

    def batch_ended(self, batch_id: str) -> bool:
        return self.client.messages.batches.retrieve(batch_id).processing_status == "ended"

    def batch_results(self, batch_id: str, schema: type[T]) -> dict[str, tuple[T | None, Usage | None, str]]:
        """custom_id -> (object or None, usage or None, error text)."""
        out: dict[str, tuple] = {}
        for r in self.client.messages.batches.results(batch_id):
            if r.result.type != "succeeded":
                out[r.custom_id] = (None, None, r.result.type)
                continue
            msg = r.result.message
            try:
                block = next(b for b in msg.content if b.type == "tool_use")
                out[r.custom_id] = (schema.model_validate(block.input), usage_from(msg.model, msg.usage, batch=True), "")
            except Exception as exc:  # noqa: BLE001 - one bad result must not lose the rest
                out[r.custom_id] = (None, usage_from(msg.model, msg.usage, batch=True), f"invalid: {exc}")
        return out


class FakeLLM:
    """For tests: returns canned objects in order and records the prompts it was sent."""

    def __init__(self, *responses: BaseModel | dict):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def structured(self, *, system: str, prompt: str, schema: type[T], role: str = "fast",
                   max_tokens: int = 8000, cache_system: bool = False) -> tuple[T, Usage]:
        self.prompts.append(prompt)
        r = self.responses.pop(0)
        obj = r if isinstance(r, schema) else schema.model_validate(
            r if isinstance(r, dict) else json.loads(r.model_dump_json()))
        return obj, Usage("fake", len(prompt) // 4, 100)
