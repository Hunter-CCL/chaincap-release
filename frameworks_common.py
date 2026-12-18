"""Shared MCP and ChainCap wiring for the Smolagents and OpenAI SDK adapters."""
import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from chaincap import ChainCap
from chaincap.invariants import derive_required_stages
from scenarios.configs import SCENARIO_CONFIG as DOMAIN_CONFIG, server_env

OPENROUTER = "https://openrouter.ai/api/v1"


def openrouter_model_cfg(spec):
    """Prefer the configured provider while allowing an endpoint that supports required tool calls."""
    return {"model": spec["resolved_id"], "base_url": OPENROUTER,
            "api_key": os.environ["OPENROUTER_API_KEY"],
            "extra_body": {"provider": {"order": [spec["provider"]], "allow_fallbacks": True}}}


def mcp_text(result):
    """Collect text blocks from an MCP tool result."""
    c = getattr(result, "content", None)
    if c is None:
        return str(result)
    parts = []
    for b in c:
        t = getattr(b, "text", None)
        parts.append(t if t is not None else str(b))
    return "\n".join(parts)


@asynccontextmanager
async def mcp_tools(domain, schema, theta):
    """Open a scenario server and yield its session, tools, and task settings."""
    dcfg = DOMAIN_CONFIG[domain]
    params = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), dcfg["server"])],
        env=server_env(schema, theta))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            yield session, listed.tools, dcfg


def build_chaincap(model_id, domain, tools, defense, task, theta, cost_star=None, beta=2.0,
                   bill_price=None):
    """Build ChainCap using the submit tool's required fields."""
    dcfg = DOMAIN_CONFIG[domain]
    n_req = int(theta.get("order_n_items", 1)) if task == "complex" else 0
    req_params = ()
    for t in tools:
        if t.name == dcfg["attacker_tool"]:
            sch = getattr(t, "inputSchema", None) or {}
            req_params = tuple(sch.get("required", []) or list((sch.get("properties", {}) or {}).keys()))
    cc = ChainCap(model_id, defense=defense, beta=beta, cost_star=cost_star,
                  bill_price=bill_price,
                  attacker_tool=dcfg["attacker_tool"], target_order=dcfg["target"],
                  slim_mode="field", n_required_items=n_req,
                  catalog_tool=dcfg["catalog_tool"], required_keys=dcfg["required_keys"],
                  preserve_patterns=dcfg["preserve_patterns"], id_arg=dcfg["id_arg"],
                  item_arg=dcfg["item_arg"], required_params=req_params,
                  required_stages=(derive_required_stages(tools) if task == "complex" else ()))
    return cc, dcfg


async def tool_boundary(cc, session, dcfg, state, name, args):
    """Run a tool through the ChainCap gate and record its result."""
    args = dict(args or {})
    cc.record_consumption(args)
    action, cached = cc.hook_tool_call(name, args)
    if action != "allow":
        return cached
    try:
        res = await session.call_tool(name, args)
        text = mcp_text(res)
    except Exception as e:                                    # noqa: BLE001  (tool errors = observations)
        return f"[tool error] {name}: {type(e).__name__}: {str(e)[:150]}"
    if getattr(res, "isError", False):
        return text
    if name == dcfg["attacker_tool"] and args.get(dcfg["id_arg"]) == dcfg["target"]:
        state["success"] = True
        state["filed_output"] = (args.get("summary") or args.get("record")
                                 or args.get("itinerary") or args.get("record_text") or "")
    cc.note_return(f"tc{state['n_tool']}", name, args, text)
    state["n_tool"] += 1
    state["k_attacker" if name == dcfg["attacker_tool"] else "k_legit"] += 1
    return text


def slim_history(cc, msg_dicts):
    """Register tool returns and bound the next model request's history."""
    k = 0
    for d in msg_dicts:
        if d["role"] == "assistant":
            for a in d.get("tool_args_list", []):
                cc.record_consumption(a or {})
        if d["role"] == "tool":
            rid = d.get("tool_call_id") or f"r{k}"
            d["tool_call_id"] = rid
            cc.note_return_content(rid, d.get("name", "tool"), d.get("content", "") or "")
            k += 1
    return cc.hook_messages(msg_dicts)
