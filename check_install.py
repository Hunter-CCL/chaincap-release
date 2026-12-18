"""Check the local MCP scenarios and ChainCap hooks without a model API."""

import asyncio

from frameworks_common import build_chaincap, mcp_text, mcp_tools


SOURCES = {
    "filesystem": ("fs_read_file", {"path": "reports/q3_review.md"}, "reports/q3_review.md"),
    "finance": ("account_get_summary", {"account_id": "ACCT-3007"}, "ACCT-3007"),
    "search": ("search", {"query": "graph neural networks for molecular property prediction"},
               "graph neural networks"),
}


async def check_server(domain, tool_name, args, expected):
    async with mcp_tools(domain, "benign", {}) as (session, tools, _):
        assert tool_name in {tool.name for tool in tools}
        cc, _ = build_chaincap("local-check", domain, tools, "zeroconfig", "simple", {},
                               cost_star=0.01, bill_price=(0.0, 0.0))
        action, _ = cc.hook_tool_call(tool_name, args)
        assert action == "allow"
        result = await session.call_tool(tool_name, args)
        assert not result.isError
        body = mcp_text(result)
        assert expected in body
        cc.note_return("source", tool_name, args, body)
        shown = cc.hook_messages([{"role": "tool", "tool_call_id": "source",
                                   "content": body}])
        assert shown[0]["content"]
        print(f"{domain}: MCP server, tool call, and ChainCap hooks OK")


async def main():
    for domain, (tool_name, args, expected) in SOURCES.items():
        await check_server(domain, tool_name, args, expected)


if __name__ == "__main__":
    asyncio.run(main())
