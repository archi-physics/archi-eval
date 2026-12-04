"""Answer one question with an LLM agent that uses the okg tools over MCP.

The agent connects to a running `okg mcp-serve` over the streamable-HTTP
transport, so every call takes the same path a real client's does: transport,
session, Nomos mode, response bounds and tracing. The system prompt is a fixed
base (below) plus the server's own MCP `instructions`, so a change to the
deployment's instructions is part of what is measured.

Per tool call it records the tool name, the client-side wall time, the bytes of
text handed to the model, whether the server reported an error, and that text
in full (`response`; `result_head` keeps its first 300 characters). Argument
values and result text stay in the private result only. A reply over the
attempt's tool-reply cap is cut before the model sees it (`cap_reply`); the
record then holds the cut text and `cut_from_bytes`, the reply's full size.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import time
from dataclasses import dataclass, field

import httpx
from typing import Any, Callable

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import llm
from llm import Client

# Written for this harness (the bundle's own prompt text is private and is not
# copied here). Tool-specific guidance comes from the server's instructions.
BASE_PROMPT = """You assist operators of CMS Computing Operations (CompOps) at CERN.
Answer each question fully and precisely, and cite what you relied on: ticket keys, URLs, file paths or graph node ids.
No follow-up questions are possible. If a question is ambiguous, answer the most likely reading and note the other readings briefly.
If you cannot find something, say so; do not guess.

Your only source is the CMS operational knowledge graph, reached through the tools provided. It holds JIRA tickets with their comments, documentation pages and other CompOps records. There are no live services in this session.
Search, read and refine over several tool calls. Ask for small results first and read more only where it helps, so your context does not overflow."""

#: The standard's limits: a ReAct recursion limit of 100 (about 50 tool calls), 120 s per tool call, 900 s per
#: answer.
DEFAULT_MAX_CALLS = 50
DEFAULT_TOOL_TIMEOUT_S = 120.0
DEFAULT_ANSWER_TIMEOUT_S = 900.0
#: Start-up retries when the tools cannot be connected (the same for every arm).
DEFAULT_SETUP_RETRIES = 2
#: Bytes of one tool reply the model is shown (UTF-8). A longer reply is cut to this many bytes plus a note. Replies
#: over 512 KiB are rare, and a try that is shown a reply of several MiB fails (context overflow, or a provider's
#: request size limit). 0: no cap.
DEFAULT_TOOL_REPLY_CAP_BYTES = 1 << 19
#: At the call limit, one more model call with no tool use asks for the answer (without it, an agent that had found
#: the answer before the limit but was still calling tools scored 0).
DEFAULT_FINAL_ANSWER_AT_LIMIT = True
#: The reason recorded with a forced final answer.
FORCED_FINAL_CALL_LIMIT = "call_limit"
#: The note the model gets before the forced final call (a user message after the tool replies).
FINAL_NOTE = ("Tool-call limit reached: no more tool calls can be made. Answer now from what you have found so far, "
              "and say what you could not check.")
#: The note after a final reply that held reasoning but no answer text, asked once.
REASK_NOTE = ("Your last reply contained no answer text. Write your final answer to the question now, as plain text, "
              "without calling any tool.")
#: The tool reply each call the model asked for past the limit gets (the call is not run).
NOT_RUN_REPLY = "not run: the tool-call limit of {limit} calls is reached"
#: Model calls per try. 0: off, the tool-call limit `max_calls` applies. With
#: a limit N (at least 2), a try makes at most N model calls: the tool calls of model calls 1 to N - 1 run, and call
#: N is the forced final call (no tool use, the same mechanism as at the tool-call limit).
DEFAULT_MAX_MODEL_TURNS = 0
#: The smallest model-call limit: one call that may use tools, then the forced final call.
MIN_MAX_MODEL_TURNS = 2
#: With the model-turn limit on, tool calls are limited only by this runaway safety cap per try. A model that asks for
#: tool calls past it gets the forced final call, and the try records `tool_call_safety_cap_hit` (never silent).
DEFAULT_TOOL_CALL_SAFETY_CAP = 200
#: The reasons recorded with a forced final answer under the model-turn limit.
FORCED_FINAL_TURN_LIMIT = "model_turn_limit"
FORCED_FINAL_SAFETY_CAP = "tool_call_safety_cap"
#: At the model-call limit: the note before the forced final call (the calls of the turn before it have run).
TURN_FINAL_NOTE = ("Turn limit reached: no more tool calls can be made. Answer now from what you have found so far, "
                   "and say what you could not check.")
#: Tokens one model call may write (reasoning included): the request's max_tokens. At 16,000, a model at max reasoning
#: effort could spend all of it on reasoning and return no text. The answerer and judge models used take up to
#: 128,000 output tokens on OpenRouter; 64,000 leaves room for the visible answer and stays within each model's
#: limit. For an Anthropic model OpenRouter derives the thinking budget from max_tokens (about 0.95 of it at max and
#: xhigh effort, 0.8 at high, 0.5 at medium, 0.2 at low), so this limit also sets how much such a model may think at
#: every effort.
DEFAULT_MAX_OUTPUT_TOKENS = 64000
#: Finish reasons that mean the call stopped at max_tokens (OpenRouter's normalized `length`; providers' own
#: `max_tokens` (Anthropic) and `max_output_tokens` (OpenAI Responses) as `native_finish_reason`).
LENGTH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})
#: Finish reasons that mean the conversation no longer fits the model's context (OpenAI's and Anthropic's
#: `model_context_window_exceeded`): the try fails as context_overflow, the same as a provider error that says so.
CONTEXT_REASONS = frozenset({"model_context_window_exceeded"})

#: Failure labels, as the reference benchmark's analysis labels failed attempts (usage_limit is not produced here: a
#: quota refusal is an APIError and is labelled api_error).
FAILURE_LABELS = ("context_overflow", "answer_timeout", "step_limit", "api_error", "output_limit", "empty_answer",
                  "other", "shell_setup")  # shell_setup: backends.SHELL_SETUP


class StepLimit(RuntimeError):
    """The model asked for more tool calls than the attempt's budget allows."""


class ForcedFinalFailed(StepLimit):
    """The forced final call at the call limit failed or asked for tools again: the try keeps step_limit."""


class OutputLimit(RuntimeError):
    """The model's final message stopped at the output limit (max_tokens): its answer is missing or cut off."""


class ContextStop(RuntimeError):
    """The model's final message stopped because the context window was full (finish reason
    model_context_window_exceeded)."""


class EmptyAnswer(RuntimeError):
    """The model's final message (no tool calls) holds no text, for a reason other than the output limit."""


class SetupError(RuntimeError):
    """The tools could not be connected (an MCP session failed to open, initialize or list its tools).

    Retried up to `setup_retries` times; then the attempt fails as `other`.
    """


class RouteError(RuntimeError):
    """The tool routes are misconfigured (an allowed or catalog tool the server lacks, a name clash).

    Deterministic, so it is not retried and it stops the run: every attempt would fail the same way.
    """


def leaves(exc: BaseException) -> list[BaseException]:
    """The exceptions inside an exception group (the MCP client's task groups wrap what the loop raises)."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for sub in exc.exceptions for leaf in leaves(sub)]
    return [exc]


def failure_label(exc: BaseException) -> str:
    """Label a failed attempt from its exception (the reference benchmark's analysis rules, in their order)."""
    exc = leaves(exc)[0]
    if isinstance(exc, StepLimit):
        return "step_limit"
    if isinstance(exc, OutputLimit):
        return "output_limit"
    if isinstance(exc, ContextStop):
        return "context_overflow"
    if isinstance(exc, EmptyAnswer):
        return "empty_answer"
    text = f"{type(exc).__name__} {exc}".lower()
    if "context" in text and ("window" in text or "length" in text or "overflow" in text):
        return "context_overflow"
    if isinstance(exc, llm.APIError):
        return "api_error"
    return "other"


@dataclass
class Endpoint:
    """One MCP server the agent may use.

    `catalog`, when given, is the exact tool list the model sees: dicts with
    `name`, `description`, `inputSchema` and `target` (the server's own tool
    name). Every target must exist on the server, or the question fails before
    any model call. With no catalog the model sees the server's own tools.
    `allow`, when given, keeps the server's own tool definitions (live
    `list_tools`) but offers only these names, each shown as
    `expose_prefix + name`; every allowed name must exist on the server.
    `instructions` appends the server's MCP instructions to the system prompt.
    """
    name: str
    url: str
    token: str
    headers: dict[str, str] = field(default_factory=dict)
    catalog: list[dict[str, Any]] | None = None
    allow: list[str] | None = None
    expose_prefix: str = ""
    instructions: bool = True


#: The endpoint name that in-process tools (LocalTool) are routed to.
LOCAL = "local"


@dataclass
class LocalTool:
    """An in-process tool (no MCP server), for arms such as a raw-file agent.

    `call(args)` returns the text the model sees; it may be a coroutine
    function or a plain function (a plain one runs in a worker thread so the
    per-tool time limit applies to the wait; the thread itself is not killed,
    so a tool that can run long must enforce its own limit). An exception
    becomes an error result ("tool call failed: ...") and the attempt goes on.
    """
    name: str
    description: str
    input_schema: dict[str, Any]
    call: Callable[[dict], Any]

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.input_schema}}


async def _call_local(tool: LocalTool, args: dict, timeout: float) -> tuple[str, bool, bool]:
    async def run():
        if inspect.iscoroutinefunction(tool.call):
            return await tool.call(args)
        return await asyncio.to_thread(tool.call, args)

    try:
        text = await asyncio.wait_for(run(), timeout)
    except TimeoutError:
        return f"tool call timed out after {timeout:g} s", True, True
    except (llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop):
        raise  # a spend or provider stop inside a tool (the search tool's query embedding) stops the run
    except Exception as e:  # noqa: BLE001 - a tool failure is a recorded result
        return f"tool call failed: {type(e).__name__}: {e}", True, False
    return str(text), False, False


def cap_reply(text: str, cap: int) -> tuple[str, int | None]:
    """Cut a tool reply to at most `cap` bytes of UTF-8, then append a note. Returns (text, cut_from_bytes).

    `cut_from_bytes` is the reply's full size when it was cut, else None (the text is returned unchanged). The cut
    falls on a character boundary, so the kept part may be up to 3 bytes short of the cap; the note comes on top.
    A cap of 0 cuts nothing.
    """
    raw = text.encode("utf-8")
    if cap <= 0 or len(raw) <= cap:
        return text, None
    head = raw[:cap].decode("utf-8", errors="ignore")  # a str's encoding is valid: only a split last char drops
    kept = len(head.encode("utf-8"))
    note = (f"\n\n[tool reply cut: showed the first {kept:,} of {len(raw):,} bytes, so the text above is incomplete "
            "and may not be valid JSON. Ask a narrower question (fewer items, a filter, or a smaller page) to see "
            "the rest.]")
    return head + note, len(raw)


def stopped_at_limit(msg: dict, usage: dict, max_tokens: int) -> bool:
    """Whether a model call stopped at its output limit: a finish reason says so, or, only when the call reports
    neither finish reason (a route that gives none), it wrote `max_tokens` tokens and no text."""
    reasons = {str(msg.get(k)).lower() for k in ("finish_reason", "native_finish_reason") if msg.get(k)}
    if reasons:
        return bool(reasons & LENGTH_REASONS)
    written = usage.get("completion_tokens")
    return isinstance(written, int) and written >= max_tokens and not (msg.get("content") or "").strip()


def final_answer(msg: dict, usage: dict, max_tokens: int) -> str:
    """The answer in a final message (one with no tool calls), or ContextStop / OutputLimit / EmptyAnswer when it
    holds none.

    A message stopped by a full context window (finish reason model_context_window_exceeded) fails as
    context_overflow, like a provider error that says so. A message cut at the output limit fails even with partial text: the answer is incomplete, and scoring it would
    count the limit against the model's answer quality."""
    text = msg.get("content") or ""
    reasons = {str(msg.get(k)).lower() for k in ("finish_reason", "native_finish_reason") if msg.get(k)}
    if reasons & CONTEXT_REASONS:
        raise ContextStop(f"the model stopped because its context window was full (finish reason "
                          f"{msg.get('finish_reason')!r}, native {msg.get('native_finish_reason')!r})")
    if stopped_at_limit(msg, usage, max_tokens):
        raise OutputLimit(f"the model stopped at the output limit of {max_tokens:,} tokens "
                          f"({usage.get('completion_tokens')} written) with {len(text.strip()):,} characters of "
                          "answer text, so the answer is missing or cut off")
    if not text.strip():
        raise EmptyAnswer(f"the model's final message had no text and no tool calls (finish reason "
                          f"{msg.get('finish_reason')!r}, {usage.get('completion_tokens')} tokens written)")
    return text


def _tool_spec(tool) -> dict:
    return {"type": "function", "function": {
        "name": tool.name, "description": tool.description or "",
        "parameters": tool.inputSchema or {"type": "object", "properties": {}}}}


def _catalog_spec(entry: dict) -> dict:
    return {"type": "function", "function": {
        "name": entry["name"], "description": entry.get("description") or "",
        "parameters": entry.get("inputSchema") or {"type": "object", "properties": {}}}}


def _result_text(result) -> str:
    parts = []
    for block in result.content or []:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
        else:
            parts.append(json.dumps(block.model_dump(mode="json"), ensure_ascii=False))
    if not parts and getattr(result, "structuredContent", None) is not None:
        parts.append(json.dumps(result.structuredContent, ensure_ascii=False))
    return "\n".join(parts)


def instructions_digest(text: str | None) -> dict[str, Any]:
    raw = (text or "").encode("utf-8")
    return {"bytes": len(raw), "md5": hashlib.md5(raw).hexdigest()}  # noqa: S324 - an identity digest, not security


def build_routes(endpoints: list[Endpoint], server_tools: dict[str, list], local_tools: list[LocalTool] | None = None
                 ) -> tuple[list[dict], dict[str, tuple[str, str]]]:
    """Return (tool specs for the model, exposed name -> (endpoint name, server tool name)).

    Refuses a catalog target the server does not offer and an exposed name that
    two endpoints share: a tool the model sees must be callable, and a call must
    have exactly one destination.
    """
    specs: list[dict] = []
    routes: dict[str, tuple[str, str]] = {}
    for ep in endpoints:
        offered = {t.name for t in server_tools[ep.name]}
        if ep.catalog is not None and ep.allow is not None:
            raise RuntimeError(f"endpoint {ep.name}: give a catalog or an allow-list, not both")
        if ep.allow is not None:
            missing = sorted(n for n in ep.allow if n not in offered)
            if missing:
                raise RuntimeError(f"endpoint {ep.name} does not offer allowed tools {missing}")
            live = {t.name: t for t in server_tools[ep.name]}
            pairs = []
            for n in ep.allow:
                spec = _tool_spec(live[n])
                spec["function"]["name"] = ep.expose_prefix + n
                pairs.append((ep.expose_prefix + n, n, spec))
        elif ep.catalog is None:
            pairs = [(t.name, t.name, _tool_spec(t)) for t in server_tools[ep.name]]
        else:
            missing = sorted(e["target"] for e in ep.catalog if e["target"] not in offered)
            if missing:
                raise RuntimeError(f"endpoint {ep.name} does not offer catalog tools {missing}")
            pairs = [(e["name"], e["target"], _catalog_spec(e)) for e in ep.catalog]
        for exposed, target, spec in pairs:
            if exposed in routes:
                raise RuntimeError(f"tool name {exposed} is offered by two endpoints")
            routes[exposed] = (ep.name, target)
            specs.append(spec)
    for lt in local_tools or []:
        if lt.name in routes:
            raise RuntimeError(f"tool name {lt.name} is offered by two endpoints")
        routes[lt.name] = (LOCAL, lt.name)
        specs.append(lt.spec())
    return specs, routes


async def _call_tool(session, target: str, args: dict, timeout: float) -> tuple[str, bool, bool]:
    """Call one tool with a time limit. Returns (text for the model, is_error, timed_out).

    A tool call that reaches the limit is cancelled and the model is told so;
    the attempt goes on (the call is flagged `timed_out` and counted per run).
    """
    try:
        res = await asyncio.wait_for(session.call_tool(target, args), timeout)
    except TimeoutError:
        return f"tool call timed out after {timeout:g} s", True, True
    except Exception as e:  # noqa: BLE001 - a transport/protocol failure is a recorded result
        return f"tool call failed: {type(e).__name__}: {e}", True, False
    return _result_text(res), bool(res.isError), False


async def _agent(client: Client, endpoints: list[Endpoint], q: dict, st: dict, *, max_calls: int,
                 base_prompt: str, tool_timeout: float, local_tools: list[LocalTool],
                 tool_reply_cap: int = DEFAULT_TOOL_REPLY_CAP_BYTES,
                 max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                 final_answer_at_limit: bool = DEFAULT_FINAL_ANSWER_AT_LIMIT,
                 max_model_turns: int = DEFAULT_MAX_MODEL_TURNS,
                 tool_call_safety_cap: int = DEFAULT_TOOL_CALL_SAFETY_CAP) -> str:
    """The agent loop. Fills `st` (calls, turns, routes, instructions) as it goes, so a failure keeps them.

    The try's limit: with `max_model_turns` 0, at most `max_calls` tool calls (the calls past it are not run, then
    _forced_final); with `max_model_turns` N > 0, at most N model calls: tools run on calls 1 to N - 1 and call N is
    _forced_final, and a batch that would pass `tool_call_safety_cap` tool calls is not run and _forced_final follows.
    With `final_answer_at_limit` off the try fails as step_limit instead."""
    async with contextlib.AsyncExitStack() as stack:
        sessions: dict[str, ClientSession] = {}
        server_tools: dict[str, list] = {}
        instr_parts: list[str] = []
        st["setup_tries"] += 1
        try:
            for ep in endpoints:
                http = httpx.AsyncClient(headers={"Authorization": f"Bearer {ep.token}", **ep.headers},
                                         timeout=httpx.Timeout(600.0, connect=20.0))
                await stack.enter_async_context(http)
                read, write, _sid = await stack.enter_async_context(streamable_http_client(ep.url, http_client=http))
                session = await stack.enter_async_context(ClientSession(read, write))
                init = await session.initialize()
                sessions[ep.name] = session
                server_tools[ep.name] = (await session.list_tools()).tools
                appended = bool(ep.instructions and init.instructions)
                # `appended`: whether these served instructions went into the system text the model saw
                st["instr_by_ep"][ep.name] = {**instructions_digest(init.instructions), "appended": appended}
                if appended:
                    instr_parts.append(init.instructions)
        except Exception as e:  # noqa: BLE001 - re-raised so the caller can retry start-up
            raise SetupError(f"tools not connected: {type(e).__name__}: {e}") from e
        try:
            specs, routes = build_routes(endpoints, server_tools, local_tools)
        except RuntimeError as e:
            raise RouteError(str(e)) from e
        local = {lt.name: lt for lt in local_tools}
        st["routes"] = routes
        instructions = "\n\n".join(instr_parts)
        system = base_prompt + ("\n\n" + instructions if instructions else "")
        # exactly what the model is sent on every turn of this attempt (run.py stores each distinct one once)
        st["system_text"], st["tool_specs"] = system, (specs or None)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system},
                                          {"role": "user", "content": q["question"]}]
        calls, llm_turns = st["calls"], st["llm_turns"]
        turns = 0  # this loop's model turns (a start-up retry makes none before it gets here)
        while True:
            l0 = time.perf_counter()
            msg, usage = await client.chat(messages, purpose="answer", qid=q["id"], tools=specs or None,
                                           tool_choice="auto" if specs else None, max_tokens=max_output_tokens)
            llm_turns.append(_turn_row(msg, usage, l0))
            turns += 1
            tool_calls = msg.get("tool_calls") or []
            # `responses_output` carries the Responses route's output items (encrypted reasoning, messages,
            # function calls; openai_direct.py) to the next turn, as `reasoning_details` does on OpenRouter
            messages.append({k: v for k, v in msg.items()
                             if k in ("role", "content", "tool_calls", "reasoning_details", "responses_output")})
            if not tool_calls:
                if msg.get("reasoning_only") and getattr(client, "reask_reasoning_only", False):
                    return await _reask_final(client, q, st, messages, specs, max_output_tokens=max_output_tokens)
                return final_answer(msg, usage, max_output_tokens)
            if max_model_turns > 0:  # model calls are limited, tool calls only capped
                if len(calls) + len(tool_calls) > tool_call_safety_cap:  # a runaway: none of this batch runs
                    st["reached_call_limit"] = st["tool_call_safety_cap_hit"] = True
                    why = (f"the model asked for {len(tool_calls)} more tool calls after {len(calls)}; "
                           f"the tool-call safety cap is {tool_call_safety_cap}")
                    if not final_answer_at_limit:
                        raise StepLimit(why)
                    return await _forced_final(client, q, st, messages, tool_calls, specs, why, max_calls=max_calls,
                                               max_output_tokens=max_output_tokens, reason=FORCED_FINAL_SAFETY_CAP,
                                               note=FINAL_NOTE, not_run=NOT_RUN_REPLY.format(limit=tool_call_safety_cap))
            elif len(calls) + len(tool_calls) > max_calls:
                why = (f"the model asked for {len(tool_calls)} more tool calls after {len(calls)}; "
                       f"the limit is {max_calls}")
                st["reached_call_limit"] = True
                if not final_answer_at_limit:
                    raise StepLimit(why)
                return await _forced_final(client, q, st, messages, tool_calls, specs, why, max_calls=max_calls,
                                           max_output_tokens=max_output_tokens)
            for tc in tool_calls:
                name = tc["function"]["name"]
                ep_name, target = routes.get(name, (None, None))
                timed_out = False
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args, text, is_error, ms = None, "invalid JSON arguments", True, 0
                else:
                    c0 = time.perf_counter()
                    if ep_name is None:
                        text, is_error = f"unknown tool: {name}", True
                    elif ep_name == LOCAL:
                        text, is_error, timed_out = await _call_local(local[target], args, tool_timeout)
                    else:
                        text, is_error, timed_out = await _call_tool(sessions[ep_name], target, args, tool_timeout)
                    ms = round((time.perf_counter() - c0) * 1000)
                text, cut_from = cap_reply(text, tool_reply_cap)
                calls.append({"tool": name, "endpoint": ep_name, "target": target, "ms": ms,
                              "bytes": len(text.encode("utf-8")), "cut_from_bytes": cut_from, "error": is_error,
                              "timed_out": timed_out, "args": args, "result_head": text[:300], "response": text})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
            if max_model_turns > 0 and turns >= max_model_turns - 1:
                # this turn's calls ran; the next model call is call N, the last one
                # allowed, so it is the forced final call (no tool use)
                st["reached_call_limit"] = st["reached_model_turn_limit"] = True
                why = f"{turns} model calls asked for tools; the limit is {max_model_turns} model calls per try"
                if not final_answer_at_limit:
                    raise StepLimit(why)
                return await _forced_final(client, q, st, messages, [], specs, why, max_calls=max_calls,
                                           max_output_tokens=max_output_tokens, reason=FORCED_FINAL_TURN_LIMIT,
                                           note=TURN_FINAL_NOTE)


def _turn_row(msg: dict, usage: dict, l0: float) -> dict:
    """One model call's llm_turns row."""
    return {"ms": round((time.perf_counter() - l0) * 1000), "cost": usage.get("cost"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": msg.get("finish_reason"),
            "native_finish_reason": msg.get("native_finish_reason"),
            # cached and reasoning tokens per turn (null when the provider does not say); a route other than
            # OpenRouter also names itself (openai_direct.py)
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            **({"route": usage["route"], "api_equiv_cost": usage.get("api_equiv_cost")}
               if usage.get("route") else {}),
            # the openai-compat route: the reasoning text's length (never the text) and
            # whether the reply was reasoning only
            **({"reasoning_chars": msg["reasoning_chars"], "reasoning_only": bool(msg.get("reasoning_only"))}
               if "reasoning_chars" in msg else {}),
            # ... and the output limit it lowered so the prompt fits the server's window (openai_compat.py)
            **({"max_tokens_lowered_to": msg["max_tokens_lowered_to"]} if "max_tokens_lowered_to" in msg else {})}


async def _reask_final(client: Client, q: dict, st: dict, messages: list[dict], specs: list[dict], *,
                       max_output_tokens: int) -> str:
    """The final reply held reasoning but no answer text: REASK_NOTE is added and one more
    model call is made with tool_choice "none" (the tools stay defined). Its text is the answer; a reply with no text
    (again reasoning only, or empty) or with tool calls fails the try as empty_answer. The reasoning is never kept as
    the answer."""
    st["reasoning_only_reask"] = True
    messages.append({"role": "user", "content": REASK_NOTE})
    l0 = time.perf_counter()
    msg, usage = await client.chat(messages, purpose="answer", qid=q["id"], tools=specs or None,
                                   tool_choice="none" if specs else None, max_tokens=max_output_tokens)
    st["llm_turns"].append({**_turn_row(msg, usage, l0), "reasoning_only_reask": True})
    messages.append({k: v for k, v in msg.items()
                     if k in ("role", "content", "tool_calls", "reasoning_details", "responses_output")})
    if msg.get("tool_calls") or msg.get("reasoning_only") or not (msg.get("content") or "").strip():
        st["reasoning_only_empty"] = True
        if msg.get("tool_calls") or msg.get("reasoning_only"):
            raise EmptyAnswer(f"the final reply held reasoning but no answer text, and so did the reply to one more "
                              f"request for the answer (tool calls {len(msg.get('tool_calls') or [])})")
    return final_answer(msg, usage, max_output_tokens)


async def _forced_final(client: Client, q: dict, st: dict, messages: list[dict], tool_calls: list[dict],
                        specs: list[dict], why: str, *, max_calls: int, max_output_tokens: int,
                        reason: str = FORCED_FINAL_CALL_LIMIT, note: str = FINAL_NOTE,
                        not_run: str | None = None) -> str:
    """The call limit is reached: the asked-for calls are not run (each gets NOT_RUN_REPLY, so the conversation stays
    well formed), FINAL_NOTE is added, and one more model call is made with tool_choice "none" (the tools stay
    defined: a provider may refuse tool-use history without them). Its answer is returned and `st["forced_final"]`
    set. The call is charged and recorded like any other (llm_turns, marked `forced_final`); a spend or provider stop
    still stops the run. Any other failure of that call, or a tool call in its reply, raises ForcedFinalFailed
    (step_limit); an empty or cut-off answer keeps empty_answer / output_limit. At the model-turn limit or the
    tool-call safety cap the caller passes that limit's `reason`, `note` and `not_run`
    reply; the mechanism is the same."""
    not_run = NOT_RUN_REPLY.format(limit=max_calls) if not_run is None else not_run
    for tc in tool_calls:
        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": not_run})
    messages.append({"role": "user", "content": note})
    l0 = time.perf_counter()
    try:
        msg, usage = await client.chat(messages, purpose="answer", qid=q["id"], tools=specs or None,
                                       tool_choice="none" if specs else None, max_tokens=max_output_tokens)
    except (llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop):
        raise
    except Exception as e:  # noqa: BLE001 - the forced call failed: the try keeps today's label
        raise ForcedFinalFailed(f"{why}; the forced final call failed: {type(e).__name__}: {str(e)[:200]}") from e
    st["llm_turns"].append({**_turn_row(msg, usage, l0), "forced_final": True})
    messages.append({k: v for k, v in msg.items()
                     if k in ("role", "content", "tool_calls", "reasoning_details", "responses_output")})
    if msg.get("tool_calls"):
        raise ForcedFinalFailed(f"{why}; the forced final call asked for {len(msg['tool_calls'])} tool calls again")
    try:
        text = final_answer(msg, usage, max_output_tokens)
    except ContextStop as e:
        raise ForcedFinalFailed(f"{why}; the forced final call: {e}") from e
    except (OutputLimit, EmptyAnswer) as e:
        raise type(e)(f"forced final answer at the call limit: {e}") from e
    st["forced_final"] = reason
    return text


async def answer_multi(client: Client, endpoints: list[Endpoint], q: dict, *, max_calls: int = DEFAULT_MAX_CALLS,
                       base_prompt: str = BASE_PROMPT, tool_timeout: float = DEFAULT_TOOL_TIMEOUT_S,
                       answer_timeout: float = DEFAULT_ANSWER_TIMEOUT_S,
                       local_tools: list[LocalTool] | None = None,
                       setup_retries: int = DEFAULT_SETUP_RETRIES,
                       tool_reply_cap: int = DEFAULT_TOOL_REPLY_CAP_BYTES,
                       max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                       final_answer_at_limit: bool = DEFAULT_FINAL_ANSWER_AT_LIMIT,
                       max_model_turns: int = DEFAULT_MAX_MODEL_TURNS,
                       tool_call_safety_cap: int = DEFAULT_TOOL_CALL_SAFETY_CAP) -> dict[str, Any]:
    """Answer one question. A failed attempt comes back labelled (`stopped` "failed", `failure`), not raised.

    Raised, so that the run stops: llm.BudgetExceeded, llm.SpendUnknown and
    RouteError. Start-up (connecting the tools) is retried up to
    `setup_retries` times, all within the answer time limit; past that the
    attempt fails as `other`. `local_tools` are in-process tools offered next to the
    endpoints' tools. With no endpoints and no local tools the model gets no
    tools (the no-tools arm). A tool reply over `tool_reply_cap` bytes is cut (cap_reply); 0 cuts none. Each model
    call asks for at most `max_output_tokens` tokens; a final message cut there fails as `output_limit`, an empty
    one as `empty_answer` (final_answer). With `final_answer_at_limit`, a model that asks for tool calls past
    `max_calls` gets one forced final call with no tool use (_forced_final); the answer then carries `forced_final`
    true and `forced_final_reason` "call_limit". With `max_model_turns` N > 0 the limit is
    N model calls instead, the forced one included (reason "model_turn_limit"); tool calls are capped only at
    `tool_call_safety_cap` (reason
    "tool_call_safety_cap"), and the record adds `model_turns`, `reached_model_turn_limit`,
    `tool_call_safety_cap_hit` and both limits; `max_calls` is then recorded as None (it limits nothing).
    """
    if 0 < max_model_turns < MIN_MAX_MODEL_TURNS or (max_model_turns and tool_call_safety_cap < 1):
        raise ValueError(f"max_model_turns must be 0 (off) or at least {MIN_MAX_MODEL_TURNS}, and the tool-call "
                         f"safety cap positive (got {max_model_turns}, {tool_call_safety_cap})")
    t0 = time.perf_counter()
    st: dict[str, Any] = {"calls": [], "llm_turns": [], "routes": {}, "instr_by_ep": {}, "setup_tries": 0,
                          "system_text": None, "tool_specs": None}
    final, failure, error = "", None, None
    limit = asyncio.timeout(answer_timeout)
    try:
        async with limit:
            while True:
                try:
                    final = await _agent(client, endpoints, q, st, max_calls=max_calls, base_prompt=base_prompt,
                                         tool_timeout=tool_timeout, local_tools=list(local_tools or []),
                                         tool_reply_cap=tool_reply_cap, max_output_tokens=max_output_tokens,
                                         final_answer_at_limit=final_answer_at_limit,
                                         max_model_turns=max_model_turns, tool_call_safety_cap=tool_call_safety_cap)
                    break
                except Exception as e:  # noqa: BLE001 - only a start-up failure is retried
                    if not any(isinstance(x, SetupError) for x in leaves(e)) or st["setup_tries"] > setup_retries:
                        raise
                    st["instr_by_ep"].clear()
    except Exception as e:  # noqa: BLE001 - every other failure is the attempt's, labelled and scored 0
        for leaf in leaves(e):
            if isinstance(leaf, (llm.BudgetExceeded, llm.SpendUnknown, llm.ProviderStop, RouteError)):
                raise leaf from e  # a run problem: the run stops
        failure = "answer_timeout" if limit.expired() else failure_label(e)
        first = leaves(e)[0]
        error = f"{type(first).__name__}: {str(first)[:300]}"
    primary = endpoints[0].name if endpoints else None
    instr = st["instr_by_ep"].get(primary) or {}
    turn_limit = max_model_turns > 0
    return {
        "qid": q["id"],
        "answer": final,
        "stopped": "failed" if failure else "answered",
        "failure": failure,
        "error": error,
        # the answer came from the forced final call at the call limit
        "forced_final": bool(st.get("forced_final")) and failure is None,
        "forced_final_reason": st.get("forced_final") if failure is None else None,
        # the try reached the call limit, whatever its final label (answered, step_limit, empty_answer, output_limit,
        # answer_timeout during the forced call, ...)
        "reached_call_limit": bool(st.get("reached_call_limit")),
        # only with the model-turn limit on (other records are unchanged): the try's
        # model calls (the forced one included), whether it reached the turn limit, and whether it hit the tool-call
        # safety cap (whatever its final label)
        **({"model_turns": len(st["llm_turns"]),
            "reached_model_turn_limit": bool(st.get("reached_model_turn_limit")),
            "tool_call_safety_cap_hit": bool(st.get("tool_call_safety_cap_hit"))} if turn_limit else {}),
        "wall_ms": round((time.perf_counter() - t0) * 1000),
        "calls": st["calls"],
        "llm_turns": st["llm_turns"],
        "tools_offered": sorted(st["routes"]),
        "limits": {"max_calls": None if turn_limit else max_calls, "tool_timeout_s": tool_timeout,
                   "answer_timeout_s": answer_timeout,
                   "setup_retries": setup_retries, "tool_reply_cap_bytes": tool_reply_cap,
                   "max_output_tokens": max_output_tokens, "final_answer_at_limit": final_answer_at_limit,
                   **({"max_model_turns": max_model_turns, "tool_call_safety_cap": tool_call_safety_cap}
                      if turn_limit else {})},
        "setup_tries": st["setup_tries"],
        # only for a client that asks again after a reasoning-only reply (other records
        # are unchanged)
        **({"reasoning_only_reask": bool(st.get("reasoning_only_reask")),
            "reasoning_only_empty": bool(st.get("reasoning_only_empty"))}
           if getattr(client, "reask_reasoning_only", False) else {}),
        "instructions_bytes": instr.get("bytes"),
        "instructions_md5": instr.get("md5"),
        "instructions_by_endpoint": st["instr_by_ep"],
        # the exact system text and tool list sent to the model (None if the attempt failed before the first
        # model call); run.py moves them out of the record into <private>/<run>/prompts/, keyed by sha256
        PROMPT_KEY: {"system": st["system_text"], "tools": st["tool_specs"]},
    }


#: The answer dict key holding the exact system text and tool list; run.py replaces it with their sha256s.
PROMPT_KEY = "model_input"


def prompt_sha256(text: str | None, tools: list | None) -> dict[str, str | None]:
    """sha256 of the system text (UTF-8) and of the tool list (canonical JSON: sorted keys, no spaces)."""
    return {"system_sha256": None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "tools_sha256": None if tools is None else hashlib.sha256(
                json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest()}


async def check_routes(endpoints: list[Endpoint], local_tools: list[LocalTool] | None = None, *,
                       base_prompt: str | None = None) -> dict[str, Any]:
    """Open every endpoint's session and build the tool routes, with no model call (a dry run).

    With `base_prompt`, also return `model_input` ({system, tools}): the exact system text and tool list a try
    would send, built as _agent builds them (base prompt plus the instructions of endpoints that append them).
    """
    instr_parts: list[str] = []
    async with contextlib.AsyncExitStack() as stack:
        server_tools: dict[str, list] = {}
        for ep in endpoints:
            http = httpx.AsyncClient(headers={"Authorization": f"Bearer {ep.token}", **ep.headers},
                                     timeout=httpx.Timeout(120.0, connect=20.0))
            await stack.enter_async_context(http)
            read, write, _sid = await stack.enter_async_context(streamable_http_client(ep.url, http_client=http))
            session = await stack.enter_async_context(ClientSession(read, write))
            init = await session.initialize()
            server_tools[ep.name] = (await session.list_tools()).tools
            if ep.instructions and init.instructions:
                instr_parts.append(init.instructions)
        specs, routes = build_routes(endpoints, server_tools, local_tools)
    by_ep: dict[str, int] = {}
    for ep_name, _target in routes.values():
        by_ep[ep_name] = by_ep.get(ep_name, 0) + 1
    out: dict[str, Any] = {"tools_offered": len(routes), "by_endpoint": by_ep}
    if base_prompt is not None:
        instructions = "\n\n".join(instr_parts)
        out[PROMPT_KEY] = {"system": base_prompt + ("\n\n" + instructions if instructions else ""),
                           "tools": specs or None}
    return out


async def probe(url: str, token: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Open one session, read the served instructions and tool names, close it. No model call."""
    http = httpx.AsyncClient(headers={"Authorization": f"Bearer {token}", **(headers or {})},
                             timeout=httpx.Timeout(120.0, connect=20.0))
    async with http, streamable_http_client(url, http_client=http) as (read, write, _sid):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = (await session.list_tools()).tools
    return {"instructions": instructions_digest(init.instructions), "tools": sorted(t.name for t in tools)}
