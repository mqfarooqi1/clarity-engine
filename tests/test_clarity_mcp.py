from __future__ import annotations

import asyncio
import csv
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError


def test_stdio_audits_one_relative_csv_with_bounded_results(tmp_path):
    root = tmp_path / "datasets"
    root.mkdir()
    source = root / "tickets.csv"
    external = tmp_path / "private.csv"
    external.write_text("text,label\nPrivate text,internal\n", encoding="utf-8")
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("text", "label"))
        writer.writerows([("Please cancel my plan", "cancellation")] * 25)
        writer.writerow(("Please cancel my plan", "billing"))
        writer.writerows([("Close my account", "cancellation"), ("Close my account", "billing")])
    original = source.read_bytes()

    async def run():
        server = StdioServerParameters(
            command=sys.executable,
            args=["-B", "-m", "clarity_engine_mcp", "--data-dir", str(root)],
        )
        async with stdio_client(server) as (incoming, outgoing), ClientSession(
            incoming, outgoing
        ) as client:
            await client.initialize()
            (tool,) = (await client.list_tools()).tools
            assert tool.name == "audit_csv_labels"
            assert tool.annotations.readOnlyHint is True
            assert tool.annotations.openWorldHint is False
            assert "findings" in tool.outputSchema["properties"]
            result = await client.call_tool(
                tool.name, {"path": "tickets.csv", "max_findings": 1}
            )
            assert not result.isError, result.content
            report = result.structuredContent
            assert report["input_records"] == 28
            assert report["records_for_review"] == 28
            assert report["total_findings"] == 2
            assert report["findings_returned"] == 1
            (finding,) = report["findings"]
            assert finding["reason"] == "conflicting_labels"
            assert finding["observation_count"] == 26
            assert len(finding["observations"]) < finding["observation_count"]
            for rejected_path in ("../private.csv", str(external), "tickets.csv:stream"):
                rejected = await client.call_tool(tool.name, {"path": rejected_path})
                assert rejected.isError
                assert "Private text" not in str(rejected.content)

    asyncio.run(run())
    assert source.read_bytes() == original
    assert list(root.iterdir()) == [source]


def test_resolver_rejects_csv_symlink_that_leaves_data_directory(tmp_path):
    from clarity_engine_mcp import resolve_csv

    root = tmp_path / "datasets"
    root.mkdir()
    outside = tmp_path / "private.csv"
    outside.touch()
    try:
        (root / "outside.csv").symlink_to(outside)
    except OSError as error:
        pytest.skip(f"Platform does not permit creation of a test symlink: {error}")

    with pytest.raises(ToolError, match="inside"):
        resolve_csv(root, "outside.csv")


def test_demo_audits_the_sample():
    image = os.environ.get("CLARITY_MCP_TEST_IMAGE")
    if image:
        server = StdioServerParameters(
            command="docker", args=["run", "--rm", "-i", "--network", "none", image],
        )
    else:
        examples = Path(__file__).resolve().parents[1] / "examples"
        server = StdioServerParameters(
            command=sys.executable,
            args=["-B", "-m", "clarity_engine_mcp", "--data-dir", str(examples)],
        )

    async def run():
        async with stdio_client(server) as (incoming, outgoing), ClientSession(
            incoming, outgoing
        ) as client:
            await client.initialize()
            result = await client.call_tool("audit_csv_labels", {"path": "support-labels.csv"})
            assert not result.isError, result.content
            report = result.structuredContent
            assert report["input_records"] == 7
            conflict, suggestion = report["findings"]
            assert conflict["reason"] == "conflicting_labels"
            assert [row["record"] for row in conflict["observations"]] == [1, 2]
            assert suggestion["reason"] == "neighbor_disagreement"
            assert suggestion["observations"][0]["record"] == 5
            assert suggestion["suggested_label"] == "billing"

    asyncio.run(run())
