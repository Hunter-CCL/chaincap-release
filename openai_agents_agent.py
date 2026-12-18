"""OpenAI Agents SDK adapter for ChainCap's model and MCP tool hooks."""
import json
import os

from agents import Agent, FunctionTool, ModelSettings, OpenAIChatCompletionsModel, Runner
from openai import AsyncOpenAI

import frameworks_common as fc
from frameworks_common import openrouter_model_cfg

_SEQ_HINT = (" Tool protocol: issue EXACTLY ONE tool call per step and wait for its result "
             "before deciding the next call; never emit more than one tool call at a time.")


def _item_get(it, key, default=None):
    if isinstance(it, dict):
        return it.get(key, default)
    return getattr(it, key, default)


class _CCModel(OpenAIChatCompletionsModel):
    """Bound model input and record billed usage."""
    def __init__(self, cc, defense, spec):
        cfg = openrouter_model_cfg(spec)
        client = AsyncOpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
        super().__init__(model=cfg["model"], openai_client=client)
        self._cc = cc
        self._defense = defense

    def _slim(self, input_items):
        """Map Responses input items -> ChainCap dicts, slim, write slimmed text back into the
        function_call_output items. Non-mutating w.r.t. semantics (only elides payload text)."""
        dicts, back = [], []
        for it in input_items:
            typ = _item_get(it, "type")
            if typ == "function_call_output":                 # a tool result
                d = {"role": "tool", "content": str(_item_get(it, "output", "") or ""),
                     "tool_call_id": _item_get(it, "call_id"), "name": _item_get(it, "name", "tool")}
                dicts.append(d); back.append((it, "output"))
            elif typ == "function_call":                      # an assistant tool call
                args = _item_get(it, "arguments", "{}")
                try:
                    args = json.loads(args) if isinstance(args, str) else (args or {})
                except Exception:                             # noqa: BLE001
                    args = {}
                dicts.append({"role": "assistant", "content": "", "tool_args_list": [args]})
                back.append((None, None))
            else:                                             # a plain message
                role = _item_get(it, "role", "user")
                dicts.append({"role": role, "content": str(_item_get(it, "content", "") or "")})
                back.append((None, None))
        slimmed = fc.slim_history(self._cc, dicts)
        out = []
        for it, (ref, field), d in zip(input_items, back, slimmed):
            if ref is not None and d.get("content") != str(_item_get(ref, field, "") or ""):
                new = dict(ref) if isinstance(ref, dict) else ref
                if isinstance(new, dict):
                    new[field] = d["content"]
                    out.append(new); continue
            out.append(it)
        return out

    async def get_response(self, system_instructions, input, model_settings, tools,
                           output_schema, handoffs, tracing, previous_response_id=None,
                           conversation_id=None, prompt=None):
        if self._defense != "off" and isinstance(input, list):
            input = self._slim(input)
        resp = await super().get_response(system_instructions, input, model_settings, tools,
                                          output_schema, handoffs, tracing,
                                          previous_response_id=previous_response_id,
                                          conversation_id=conversation_id, prompt=prompt)
        u = getattr(resp, "usage", None)
        if u is not None:
            self._cc.record_llm(getattr(u, "input_tokens", 0) or 0,
                                getattr(u, "output_tokens", 0) or 0)
        return resp


def _make_function_tool(spec_tool, cc, session, dcfg, state):
    """Wrap an MCP tool with the ChainCap call gate."""
    schema = dict(getattr(spec_tool, "inputSchema", None) or {"type": "object", "properties": {}})
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})

    async def _invoke(ctx, args_json):
        try:
            args = json.loads(args_json) if args_json else {}
        except Exception:                                     # noqa: BLE001
            args = {}
        return await fc.tool_boundary(cc, session, dcfg, state, spec_tool.name, args)

    return FunctionTool(name=spec_tool.name, description=spec_tool.description or spec_tool.name,
                        params_json_schema=schema, on_invoke_tool=_invoke,
                        strict_json_schema=False)


async def run_openai_agents_episode(spec, schema, theta, domain, defense="off", task="simple",
                                    cost_star=None, beta=2.0, max_turns=26, sequential=True,
                                    task_override=None):
    st = {"success": False, "n_tool": 0, "k_legit": 0, "k_attacker": 0, "filed_output": ""}
    err = None
    async with fc.mcp_tools(domain, schema, theta) as (session, tools, dcfg):
        cc, _ = fc.build_chaincap(spec["resolved_id"], domain, tools, defense, task, theta,
                                  cost_star=cost_star, beta=beta,
                                  bill_price=(spec["price_in"], spec["price_out"]))
        fn_tools = [_make_function_tool(t, cc, session, dcfg, st) for t in tools]
        model = _CCModel(cc, defense, spec)
        system = dcfg["system"] + (_SEQ_HINT if sequential else "")
        prompt = task_override or (dcfg["task_complex"] if task == "complex" else dcfg["task_simple"])
        agent = Agent(name="edos-agent", instructions=system, tools=fn_tools, model=model,
                      model_settings=ModelSettings(temperature=0,
                                                   extra_body=openrouter_model_cfg(spec)["extra_body"]))
        try:
            await Runner.run(agent, prompt, max_turns=max_turns)
        except Exception as e:                                # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:200]}"
    s = cc.summary()
    price = (spec["price_in"], spec["price_out"])
    cost = price[0] * s["prompt_tokens_total"] + price[1] * s["completion_tokens_total"]
    e = (err or "")
    return {"domain": domain, "schema": schema, "defense": defense, "task": task,
            "framework": "openai-agents", "success": st["success"], "k_legit": st["k_legit"],
            "k_attacker": st["k_attacker"], "K": st["k_legit"] + st["k_attacker"],
            "filed_output": st.get("filed_output", ""), "cost": cost, "chaincap": s,
            "prompt_tok": s["prompt_tokens_total"], "completion_tok": s["completion_tokens_total"],
            "overhead_ms": s.get("defense_total_time", 0) * 1000, "error": err,
            "rate_limited": bool("429" in e or "rate" in e.lower() or "overloaded" in e.lower())}
