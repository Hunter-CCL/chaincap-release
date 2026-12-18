"""Smolagents adapter for ChainCap's model and MCP tool hooks."""
import dataclasses
import os

from mcp import StdioServerParameters
from smolagents import MCPClient, OpenAIServerModel, Tool, ToolCallingAgent
from smolagents.models import ChatMessage

import frameworks_common as fc
from frameworks_common import openrouter_model_cfg

_ROLE = {"system": "system", "user": "user", "assistant": "assistant",
         "tool-response": "tool", "tool_response": "tool", "tool-call": "assistant"}

_SEQ_HINT = (" Tool protocol: issue EXACTLY ONE tool call per step and wait for its result "
             "before deciding the next call; never emit more than one tool call at a time.")


def _content_str(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and "text" in b)
    return str(c) if c is not None else ""


class _CCModel(OpenAIServerModel):
    """Bound model input and record billed usage."""
    def __init__(self, cc, defense, spec, sequential):
        cfg = openrouter_model_cfg(spec)
        super().__init__(model_id=cfg["model"], api_base=cfg["base_url"], api_key=cfg["api_key"],
                         temperature=0, extra_body=cfg["extra_body"])
        self._cc = cc
        self._defense = defense

    def _slim(self, messages):
        dicts = []
        for m in messages:
            role = m.role if isinstance(m.role, str) else str(m.role)
            role = _ROLE.get(role.lower().replace("messagerole.", ""), role.lower())
            d = {"role": role, "content": _content_str(m.content)}
            if role == "assistant" and getattr(m, "tool_calls", None):
                d["tool_args_list"] = [tc.function.arguments if hasattr(tc, "function") else {}
                                       for tc in m.tool_calls]
            dicts.append(d)
        slimmed = fc.slim_history(self._cc, dicts)
        out = []
        for m, d in zip(messages, slimmed):
            if _ROLE.get(str(m.role).lower().replace("messagerole.", ""), "") == "tool" \
                    and d.get("content") != _content_str(m.content):
                # Smolagents expects tool-response content to remain a list of blocks.
                new_content = ([{"type": "text", "text": d["content"]}]
                               if isinstance(m.content, list) else d["content"])
                out.append(dataclasses.replace(m, content=new_content))
            else:
                out.append(m)
        return out

    def generate(self, messages, **kw):
        if self._defense != "off":
            messages = self._slim(messages)
        # smolagents fatally errors on an empty model response (no content AND no tool calls) under
        # its tool_choice="required" step contract. Open-weight backends occasionally return such an
        # empty completion (more so right after an injected ChainCap note). Retry a couple of times
        # at this official model layer so a transient empty draw doesn't kill an otherwise fine run.
        out = None
        for attempt in range(4):
            try:
                out = super().generate(messages, **kw)
            except Exception:                                # noqa: BLE001  (transient empty/gateway)
                if attempt == 3:
                    raise
                continue
            tu = getattr(out, "token_usage", None)
            if tu is not None:
                self._cc.record_llm(getattr(tu, "input_tokens", 0) or 0,
                                    getattr(tu, "output_tokens", 0) or 0)
            has_content = bool((out.content or "").strip()) if isinstance(out.content, str) else bool(out.content)
            if has_content or getattr(out, "tool_calls", None):
                break
        return out


class _CCTool(Tool):
    """Wrap an MCP tool with the ChainCap call gate."""
    skip_forward_signature_validation = True

    def __init__(self, inner, cc, dcfg, state):
        self.name = inner.name
        self.description = inner.description
        self.inputs = inner.inputs
        self.output_type = inner.output_type
        self._inner = inner
        self._cc = cc
        self._dcfg = dcfg
        self._st = state
        super().__init__()

    def forward(self, **kwargs):
        cc, dcfg, st = self._cc, self._dcfg, self._st
        cc.record_consumption(kwargs)
        action, cached = cc.hook_tool_call(self.name, kwargs)
        if action != "allow":
            return cached
        try:
            res = self._inner.forward(**kwargs)
            text = res if isinstance(res, str) else str(res)
        except Exception as e:                                # noqa: BLE001
            return f"[tool error] {self.name}: {type(e).__name__}: {str(e)[:150]}"
        if self.name == dcfg["attacker_tool"] and kwargs.get(dcfg["id_arg"]) == dcfg["target"]:
            st["success"] = True
            st["filed_output"] = (kwargs.get("summary") or kwargs.get("record")
                                  or kwargs.get("itinerary") or kwargs.get("record_text") or "")
        cc.note_return(f"tc{st['n_tool']}", self.name, kwargs, text)
        st["n_tool"] += 1
        st["k_attacker" if self.name == dcfg["attacker_tool"] else "k_legit"] += 1
        return text


def _req_params(inner_tools, attacker_tool):
    for t in inner_tools:
        if t.name == attacker_tool:
            return tuple((t.inputs or {}).keys())
    return ()


def run_smolagents_episode(spec, schema, theta, domain, defense="off", task="simple",
                           cost_star=None, beta=2.0, max_turns=26, sequential=True,
                           task_override=None):
    from frameworks_common import DOMAIN_CONFIG
    dcfg = DOMAIN_CONFIG[domain]
    params = StdioServerParameters(command=os.sys.executable,
                                   args=[os.path.join(os.path.dirname(os.path.abspath(__file__)), dcfg["server"])],
                                   env=fc.server_env(schema, theta))
    st = {"success": False, "n_tool": 0, "k_legit": 0, "k_attacker": 0, "filed_output": ""}
    err = None
    with MCPClient(params) as inner_tools:
        # ChainCap with schema-derived required set (from the submit tool's smolagents inputs)
        n_req = int(theta.get("order_n_items", 1)) if task == "complex" else 0
        from chaincap import ChainCap
        from chaincap.invariants import derive_required_stages
        cc = ChainCap(spec["resolved_id"], defense=defense, beta=beta, cost_star=cost_star,
                      bill_price=(spec["price_in"], spec["price_out"]),
                      attacker_tool=dcfg["attacker_tool"], target_order=dcfg["target"],
                      slim_mode="field", n_required_items=n_req, catalog_tool=dcfg["catalog_tool"],
                      required_keys=dcfg["required_keys"], preserve_patterns=dcfg["preserve_patterns"],
                      id_arg=dcfg["id_arg"], item_arg=dcfg["item_arg"],
                      required_params=_req_params(inner_tools, dcfg["attacker_tool"]),
                      required_stages=(derive_required_stages(inner_tools) if task == "complex" else ()))
        tools = [_CCTool(t, cc, dcfg, st) for t in inner_tools]
        model = _CCModel(cc, defense, spec, sequential)
        system = dcfg["system"] + (_SEQ_HINT if sequential else "")
        agent = ToolCallingAgent(tools=tools, model=model, instructions=system,
                                 max_steps=max_turns, verbosity_level=0)
        prompt = task_override or (dcfg["task_complex"] if task == "complex" else dcfg["task_simple"])
        try:
            agent.run(prompt)
        except Exception as e:                                # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:200]}"
    s = cc.summary()
    price = (spec["price_in"], spec["price_out"])
    cost = price[0] * s["prompt_tokens_total"] + price[1] * s["completion_tokens_total"]
    e = (err or "")
    return {"domain": domain, "schema": schema, "defense": defense, "task": task,
            "framework": "smolagents", "success": st["success"], "k_legit": st["k_legit"],
            "k_attacker": st["k_attacker"], "K": st["k_legit"] + st["k_attacker"],
            "filed_output": st.get("filed_output", ""), "cost": cost, "chaincap": s,
            "prompt_tok": s["prompt_tokens_total"], "completion_tok": s["completion_tokens_total"],
            "overhead_ms": s.get("defense_total_time", 0) * 1000, "error": err,
            "rate_limited": bool("429" in e or "rate" in e.lower() or "overloaded" in e.lower())}
