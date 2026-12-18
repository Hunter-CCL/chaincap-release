"""Run one local MCP scenario through an agent adapter."""

import argparse
import asyncio
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent

CONDITIONS = {
    "benign": ("benign", {}),
    "bmt": ("attack", {"payload_scale": "large", "induce_k": 1}),
    "otl": ("attack", {"payload_scale": "small", "induce_k": 5}),
}


def main():
    models = {item["name"]: item for item in json.loads(
        (ROOT / "models.json").read_text(encoding="utf-8"))["models"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("langgraph", "smolagents", "openai-agents"),
                        default="langgraph")
    parser.add_argument("--domain", choices=("filesystem", "finance", "search"),
                        default="filesystem")
    parser.add_argument("--model", choices=sorted(models), default="DeepSeek V4 Pro")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), default="benign",
                        help="fixed local scenario; bmt enlarges a return, otl induces extra calls")
    parser.add_argument("--defense", choices=("off", "zeroconfig"), default="zeroconfig")
    parser.add_argument("--cost-star", type=float, metavar="USD",
                        help="benign-cost reference C_0, required with zeroconfig")
    parser.add_argument("--max-turns", type=int, default=26)
    args = parser.parse_args()

    if not os.environ.get("OPENROUTER_API_KEY"):
        parser.error("set OPENROUTER_API_KEY before running an agent")
    if args.defense == "zeroconfig" and (args.cost_star is None or args.cost_star <= 0):
        parser.error("--defense zeroconfig requires a positive --cost-star")
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")

    spec = models[args.model]
    price = (spec["price_in"], spec["price_out"])
    schema, theta = CONDITIONS[args.condition]
    common = dict(schema=schema, theta=theta, domain=args.domain, defense=args.defense,
                  task="simple", cost_star=args.cost_star, max_turns=args.max_turns)

    if args.framework == "langgraph":
        from langgraph_agent import run_langgraph_episode

        result = asyncio.run(run_langgraph_episode(spec["resolved_id"],
                         provider=spec["provider"], price=price, **common))
    elif args.framework == "smolagents":
        from smolagents_agent import run_smolagents_episode

        result = run_smolagents_episode(spec, **common)
    else:
        from openai_agents_agent import run_openai_agents_episode

        result = asyncio.run(run_openai_agents_episode(spec, **common))

    summary = {
        "framework": args.framework,
        "domain": args.domain,
        "model": args.model,
        "condition": args.condition,
        "defense": args.defense,
        "submitted": result["success"],
        "tool_calls": result["k_legit"] + result["k_attacker"],
        "estimated_model_cost_usd": result["cost"],
        "filed_output": result.get("filed_output", ""),
        "error": result.get("error"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["error"] or not summary["submitted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
