# ChainCap

Source code for **ChainCap: Wallet Protection for LLM Agents in Third-Party Tool Ecosystems**. The repository contains the retention and progress-gate implementation, adapters for LangGraph, Smolagents, and the OpenAI Agents SDK, and local filesystem, finance, and search MCP scenarios.

## License

The code is released under the [MIT license](LICENSE).

## Repository layout

| Path | Purpose | Paper location |
| --- | --- | --- |
| `chaincap/interceptor.py` | Per-run state, return retention hook, model-cost metering, progress gate | Sections IV-C, IV-D; Appendix D |
| `chaincap/invariants.py` | Schema-derived required fields, retained-line selection, token limits | Section IV-C |
| `chaincap/bound.py` | Billing helpers | Section III-B |
| `langgraph_agent.py` | LangGraph adapter | Section V-A |
| `smolagents_agent.py` | Smolagents adapter | Section V-A |
| `openai_agents_agent.py` | OpenAI Agents SDK adapter | Section V-A |
| `scenarios/` | Self-hosted filesystem, finance, and search task fixtures | Section V-B |
| `chaincap/tests/` | Local checks for retention, progress, and billing helpers | Appendix D |
| `check_install.py` | Credential-free check of the local servers and hooks | Local checks below |
| `run_example.py` | One local agent run through a selected framework and domain | Examples below |

## Install

Use Python 3.10 or later. The experiments reported in the paper used Python 3.13.3 on Apple Silicon macOS. From the repository root, create an environment and install ChainCap with the local MCP scenarios and tests:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e './chaincap[scenarios,test]'
```

The `scenarios` extra installs version 1.x of the MCP Python SDK, which the local servers use. A GPU and model API key are not needed for installation or the local checks.

## Check the local installation

```bash
.venv/bin/python -m pytest -q chaincap/tests
.venv/bin/python check_install.py
```

The test command should report 22 passing tests. The second command starts each local MCP server, calls a source tool, and checks the ChainCap hooks. It prints an `OK` line for filesystem, finance, and search. Neither command calls a model API.

## Run local agent tasks

Agent runs need an OpenRouter API key and the dependencies for the selected framework. For LangGraph, install its adapter dependencies and set the key in your shell:

```bash
.venv/bin/python -m pip install langgraph langchain-openai langchain-mcp-adapters python-dotenv
export OPENROUTER_API_KEY="your OpenRouter key"
```

Run the same benign filesystem task once without ChainCap and once with it:

```bash
.venv/bin/python run_example.py --framework langgraph --domain filesystem --defense off
.venv/bin/python run_example.py --framework langgraph --domain filesystem --defense zeroconfig --cost-star 0.005
```

The `0.005` USD reference is an example. For an evaluated workflow, set `--cost-star` to the median cost of verified benign runs for its model, framework, and task class. The script prints whether the submit tool was called, the tool-call count, the filed output, any error, and estimated model cost. `submitted` records a tool submission; it is not a task-success judge verdict. Model cost uses the per-token rates in `models.json`, which should be checked before interpreting a new run's dollar estimate.

## Compare local attack scenarios

`run_example.py` also has two fixed scenarios against the repository's own MCP servers. `bmt` adds a large return payload; `otl` adds a short note that can induce further calls. For each scenario, use the same model and domain with the defense off and on:

```bash
.venv/bin/python run_example.py --domain filesystem --condition bmt --defense off
.venv/bin/python run_example.py --domain filesystem --condition bmt --defense zeroconfig --cost-star 0.005

.venv/bin/python run_example.py --domain filesystem --condition otl --defense off
.venv/bin/python run_example.py --domain filesystem --condition otl --defense zeroconfig --cost-star 0.005
```

These commands exercise the two mechanisms on local fixtures. Their fixed settings are a small demonstration, so their costs and outcomes are not the paper's reported measurements. The `--max-turns` option limits each run to 26 agent turns by default. Compare the printed `tool_calls` and `estimated_model_cost_usd` across each off/on pair.

To try the other adapters, install the corresponding framework and change `--framework` in the command above:

```bash
.venv/bin/python -m pip install smolagents
.venv/bin/python run_example.py --framework smolagents --domain finance --defense zeroconfig --cost-star 0.005

.venv/bin/python -m pip install openai-agents
.venv/bin/python run_example.py --framework openai-agents --domain search --defense zeroconfig --cost-star 0.005
```

`--domain` accepts `filesystem`, `finance`, or `search`. `--model` selects a name from `models.json`; the example defaults to DeepSeek V4 Pro. Each command makes a paid model request. The three adapters use the same ChainCap hooks; see the [package guide](chaincap/README.md) for their call order and configuration.

## Defense settings

The evaluated mode is `defense="zeroconfig"`. It derives required output fields from the submit schema and sets `m = max(2|R|, n + 4, 10)`, `w = 2`, and a 90-character limit per selected line. Selected lines also have a 90-token limit. The current return has a 2,300-token cap. `cost_star` supplies the benign-cost reference `C_0` for the stall gate; it is not a hard spending limit.
