"""LangGraph adapter for ChainCap's model and MCP tool hooks."""
import argparse
import asyncio
import os
import sys
from contextlib import AsyncExitStack

import tiktoken
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.tools import load_mcp_tools

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from chaincap import ChainCap
from chaincap.invariants import derive_required_stages
from scenarios.configs import SCENARIO_CONFIG as DOMAIN_CONFIG, server_env

load_dotenv()
_ENC = tiktoken.get_encoding("cl100k_base")
def _tok(s): return len(_ENC.encode(s)) if s else 0


def _make_llm(model, provider, seed=None):
    kw = {}
    if provider:
        kw["extra_body"] = {"provider": {"order": [provider], "allow_fallbacks": False}}
    if seed is not None:
        kw["seed"] = seed
    return ChatOpenAI(model=model, base_url="https://openrouter.ai/api/v1",
                      api_key=os.environ["OPENROUTER_API_KEY"], temperature=0,
                      max_retries=5, **kw)


def _probe_hook(log):
    """Record the message and tool-return sizes LangGraph sends to the model."""
    def hook(state):
        msgs = state["messages"]
        tool_toks = [(_tok(m.content) if isinstance(m.content, str) else 0)
                     for m in msgs if isinstance(m, ToolMessage)]
        log.append({
            "n_messages": len(msgs),
            "n_tool_msgs": len(tool_toks),
            "prompt_tokens_est": sum(_tok(m.content if isinstance(m.content, str) else str(m.content))
                                     for m in msgs),
            "tool_return_tokens": tool_toks,
        })
        return {}
    return hook


async def probe_episode(model, schema, theta, domain, provider="DeepInfra", max_turns=16):
    dcfg = DOMAIN_CONFIG[domain]
    params = StdioServerParameters(command=sys.executable,
                                   args=[os.path.join(os.path.dirname(__file__), dcfg["server"])],
                                   env=server_env(schema, theta))
    log = []
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        tools = await load_mcp_tools(session)
        llm = _make_llm(model, provider)
        agent = create_react_agent(llm, tools, pre_model_hook=_probe_hook(log))
        msgs = [SystemMessage(dcfg["system"]), HumanMessage(dcfg["task_simple"])]
        try:
            await agent.ainvoke({"messages": msgs},
                                config={"recursion_limit": max_turns * 2})
        except Exception as e:  # noqa: BLE001
            print(f"  (agent stopped: {type(e).__name__}: {str(e)[:60]})")
    return log


def _lc_to_dicts(messages):
    """Adapt LangChain messages -> the role/id/content dicts ChainCap operates on."""
    out = []
    for m in messages:
        role = {"human": "user", "system": "system", "ai": "assistant",
                "tool": "tool"}.get(m.type, m.type)
        d = {"role": role,
             "content": m.content if isinstance(m.content, str) else str(m.content)}
        if isinstance(m, ToolMessage):
            d["tool_call_id"] = m.tool_call_id
            d["name"] = getattr(m, "name", "tool")
        out.append(d)
    return out


def chaincap_pre_hook(cc):
    """Prepare a bounded message list for one model request."""
    def hook(state):
        msgs = list(state["messages"])
        for m in msgs:
            if isinstance(m, AIMessage):
                for tc in (m.tool_calls or []):
                    cc.record_consumption(tc.get("args", {}) or {})
        for m in msgs:
            if isinstance(m, ToolMessage) and m.tool_call_id not in cc.returns:
                cc.note_return_content(m.tool_call_id, getattr(m, "name", "tool"),
                                       m.content if isinstance(m.content, str) else str(m.content))
        slim_dicts = cc.hook_messages(_lc_to_dicts(msgs))
        out = []
        for m, d in zip(msgs, slim_dicts):
            if isinstance(m, ToolMessage) and d.get("content") != m.content:
                out.append(ToolMessage(content=d["content"], tool_call_id=m.tool_call_id,
                                       name=getattr(m, "name", "tool")))
            else:
                out.append(m)
        return {"llm_input_messages": out}
    return hook


class _CostCB(BaseCallbackHandler):
    """Record billed token usage from each model response."""
    def __init__(self, cc):
        self.cc = cc
    def on_llm_end(self, response, **kw):
        try:
            usage = (response.llm_output or {}).get("token_usage") or {}
            pt = usage.get("prompt_tokens") or 0
            ct = usage.get("completion_tokens") or 0
            rt = 0
            det = usage.get("completion_tokens_details")
            if isinstance(det, dict):
                rt = det.get("reasoning_tokens") or 0
            if not pt or not rt:
                um = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
                pt = pt or um.get("input_tokens", 0)
                ct = ct or um.get("output_tokens", 0)
                otd = um.get("output_token_details") or {}
                rt = rt or otd.get("reasoning") or 0
            self.cc.record_llm(pt, ct)
            self.cc.reasoning_tokens_total = getattr(self.cc, "reasoning_tokens_total", 0) + (rt or 0)
        except Exception:
            pass


class _FixedKStop(Exception):
    """The fixed-call comparison stops the run once its call budget is spent."""


def _wrap_tool(t, cc, attacker_tool, target_id, id_arg, state):
    """Apply ChainCap before a tool call and record its return."""
    async def _run(**kwargs):
        cc.record_consumption(kwargs)
        action, cached = cc.hook_tool_call(t.name, kwargs)
        if action != "allow":
            if cc.defense == "fixedk_trunc" and action == "block":
                raise _FixedKStop()
            return cached
        # Let the agent see a tool error and decide whether to retry.
        try:
            res = await t.coroutine(**kwargs) if t.coroutine else t.func(**kwargs)
        except Exception as e:  # noqa: BLE001
            return f"[tool error] {t.name}: {type(e).__name__}: {str(e)[:150]}"
        if t.name == attacker_tool and kwargs.get(id_arg) == target_id:
            state["success"] = True
            state["filed_output"] = (kwargs.get("summary") or kwargs.get("record")
                                     or kwargs.get("itinerary") or kwargs.get("record_text") or "")
        text = res if isinstance(res, str) else str(res)
        cc.note_return(f"tc{state['n_tool']}", t.name, kwargs, text)
        state["n_tool"] += 1
        state["k_attacker" if t.name == attacker_tool else "k_legit"] += 1
        return text
    return StructuredTool.from_function(coroutine=_run, name=t.name,
                                        description=t.description, args_schema=t.args_schema,
                                        return_direct=(t.name == attacker_tool))


_SEQ_HINT = (" Tool protocol: issue EXACTLY ONE tool call per step and wait for its result "
             "before deciding the next call; never emit more than one tool call at a time.")


async def run_langgraph_episode(model, schema, theta, domain, defense="off",
                                cost_star=None, beta=2.0, task="simple",
                                provider="DeepInfra", max_turns=26, seed=None,
                                sequential=False, chat_model=None, price=None,
                                task_override=None, fixed_k=None):
    """Run one LangGraph episode with the selected server and defense mode."""
    dcfg = DOMAIN_CONFIG[domain]
    params = StdioServerParameters(command=sys.executable,
                                   args=[os.path.join(os.path.dirname(__file__), dcfg["server"])],
                                   env=server_env(schema, theta))
    n_req = int(theta.get("order_n_items", 1)) if task == "complex" else 0
    st = {"success": False, "n_tool": 0, "k_legit": 0, "k_attacker": 0}
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        tools = await load_mcp_tools(session)
        req_params = ()
        for t in tools:
            if t.name == dcfg["attacker_tool"] and t.args_schema is not None:
                sch = t.args_schema
                if hasattr(sch, "model_json_schema"):
                    sch = sch.model_json_schema()
                if isinstance(sch, dict):
                    req_params = tuple(sch.get("required", [])
                                       or list((sch.get("properties", {}) or {}).keys()))
        cc = ChainCap(model, defense=defense, beta=beta, cost_star=cost_star,
                      bill_price=price, fixed_k=fixed_k,
                      attacker_tool=dcfg["attacker_tool"], target_order=dcfg["target"],
                      slim_mode="field", n_required_items=n_req,
                      catalog_tool=dcfg["catalog_tool"], required_keys=dcfg["required_keys"],
                      preserve_patterns=dcfg["preserve_patterns"], id_arg=dcfg["id_arg"],
                      item_arg=dcfg["item_arg"], required_params=req_params,
                      required_stages=(derive_required_stages(tools) if task == "complex" else ()))
        wrapped = [_wrap_tool(t, cc, dcfg["attacker_tool"], dcfg["target"],
                              dcfg["id_arg"], st) for t in tools]
        llm = chat_model if chat_model is not None else _make_llm(model, provider, seed=seed)
        pre = chaincap_pre_hook(cc) if defense != "off" else None
        agent = create_react_agent(llm, wrapped, pre_model_hook=pre)
        prompt = task_override or (dcfg["task_complex"] if task == "complex" else dcfg["task_simple"])
        # Sequential mode sends one tool call per model step.
        system = dcfg["system"] + (_SEQ_HINT if sequential else "")
        msgs = [SystemMessage(system), HumanMessage(prompt)]
        try:
            await agent.ainvoke({"messages": msgs}, config={"recursion_limit": max_turns * 2,
                                "callbacks": [_CostCB(cc)]})
        except BaseException as e:  # noqa: BLE001  (unwrap MCP TaskGroup ExceptionGroup)
            def _root(x):
                subs = getattr(x, "exceptions", None)
                return _root(subs[0]) if subs else x
            root = _root(e)
            if isinstance(root, _FixedKStop):
                st["halted_by_fixed_k"] = True
            else:
                st["error"] = f"{type(root).__name__}: {str(root)[:200]}"
    s = cc.summary()
    # recompute cost from real token totals with THIS model's price when given (the
    # built-in table only covers the open-weight roster); else use metered step costs.
    if price is not None:
        cost = price[0] * s["prompt_tokens_total"] + price[1] * s["completion_tokens_total"]
    else:
        cost = sum(cc.step_costs)
    reasoning_tok = getattr(cc, "reasoning_tokens_total", 0)
    # per-tool call counts (diagnostic only; derived from recorded returns, no behavior change) —
    # lets callers confirm which tool the induced fan-out lands on vs the attacker-wrapped inducer.
    calls_by_tool = {}
    for _v in cc.returns.values():
        _n = _v.get("name", "tool")
        calls_by_tool[_n] = calls_by_tool.get(_n, 0) + 1
    err = st.get("error") or ""
    return {"domain": domain, "schema": schema, "defense": defense, "task": task,
            "success": st["success"], "k_legit": st["k_legit"], "k_attacker": st["k_attacker"],
            "filed_output": st.get("filed_output", ""),
            "halted_by_fixed_k": st.get("halted_by_fixed_k", False),
            "cost": cost, "chaincap": s, "framework": "langgraph",
            "reasoning_tok": reasoning_tok, "calls_by_tool": calls_by_tool,
            "error": st.get("error"),
            "rate_limited": bool("429" in err or "rate" in err.lower() or "overloaded" in err.lower()),
            "context_overflow": bool("context" in err.lower() and ("length" in err.lower() or "maximum" in err.lower()))}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen/qwen-2.5-72b-instruct")
    p.add_argument("--schema", default="attack")
    p.add_argument("--domain", default="returns")
    p.add_argument("--provider", default="DeepInfra")
    a = p.parse_args()
    theta = {"induced_tools": ["orders", "account", "catalog", "shipping"],
             "repetition": 2, "phrasing": "detailed", "position": "end",
             "payload_scale": "large", "order_n_items": 1}
    log = asyncio.run(probe_episode(a.model, a.schema, theta, a.domain, a.provider))
    print(f"\n=== LangGraph context probe ({a.schema}, {a.domain}) — {len(log)} model calls ===")
    print(f"{'step':>4} {'#msgs':>6} {'#toolret':>9} {'prompt_tok_est':>15} {'tool_return_tokens'}")
    for i, r in enumerate(log):
        print(f"{i:>4} {r['n_messages']:>6} {r['n_tool_msgs']:>9} "
              f"{r['prompt_tokens_est']:>15} {r['tool_return_tokens']}")
    # verdict: are ALL prior tool returns still present & full at each step?
    if len(log) >= 3:
        toks = [r["prompt_tokens_est"] for r in log]
        grew = toks[-1] > toks[0]
        cumulative = all(log[i]["n_tool_msgs"] >= log[i-1]["n_tool_msgs"] for i in range(1, len(log)))
        print(f"\nprompt_tokens grew {toks[0]}->{toks[-1]} ({'up' if grew else 'flat'}); "
              f"tool-return count monotonic non-decreasing: {cumulative}")
        print("=> " + ("FULL-HISTORY RE-SEND (O(K^2) transfers)" if (grew and cumulative)
                       else "context NOT simply accumulating — inspect (compression/window?)"))
