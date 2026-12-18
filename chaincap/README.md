# ChainCap package

Create one `ChainCap` object per agent run. Wire `hook_messages` and `record_llm` at the model-call boundary. Wire `hook_tool_call` before a tool call and `note_return` after its real result. A blocked call is **not** dispatched to the tool. The same object holds cost, retained-return, and task-progress state throughout that run.

```python
from chaincap import ChainCap, derive_required_params

required = derive_required_params(submit_tool.inputSchema)
cc = ChainCap(
    model=model_id,
    defense="zeroconfig",
    cost_star=benign_reference_usd,
    target_order=task_target,
    attacker_tool=submit_tool.name,
    id_arg=target_field,
    required_params=required,
    n_required_items=number_of_required_items,
    bill_price=(input_usd_per_token, output_usd_per_token),
)

# Before each model request:
messages_for_model = cc.hook_messages(messages)
# After the provider returns usage for that request:
cc.record_llm(prompt_tokens, completion_tokens)

# Before a tool call:
action, substitute = cc.hook_tool_call(tool_name, tool_args)
if action == "allow":
    result = invoke_tool(tool_name, tool_args)
    cc.note_return(tool_call_id, tool_name, tool_args, result)
else:
    result = substitute
```

The snippet shows the hook order; `submit_tool`, the model, and `invoke_tool` come from the host agent framework. The repository's three adapters show the concrete framework wiring.

`cost_star` is the deployment reference `C_0`. The paper sets it from median benign cost for each evaluated configuration. In deployment, it can be estimated from verified successful runs grouped by model, framework, and task class. For a new workflow, an operator can supply an initial spending allowance and update it as verified runs accumulate. Reaching `C_0` does not itself block a call: the gate also requires `w` consecutive non-progressing calls.

`required_params` comes from the trusted submit schema. The gate registers first-time target resolution, configured required stages, and previously unverified items as progress. Repeating a completed lookup or changing an already filled value does not create another progress event. A monitoring task can declare each scheduled asset–time observation as a separate required item.

The `summary()` field called `bound_satisfied` is a legacy comparison to `beta * cost_star`. It is **not** the paper's conditional analytical bound `A^bnd(τ)`. The paper derives that bound from retained-return and call-count terms in Section IV-E. The default `zeroconfig` mode does not use `beta * cost_star` as a hard stop.

## Dependencies

The core package requires `tiktoken`; the evaluation adapters have additional framework and model-provider dependencies. See the repository [README](../README.md) and [LICENSE](../LICENSE).
