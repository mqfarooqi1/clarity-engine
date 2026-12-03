"""Serve the local Clarity Engine label audit over MCP stdio."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from label_audit import audit_labels, read_records

MAX_BYTES = 2 * 1024 * 1024
MAX_RECORDS = 5_000
MAX_FINDINGS = 25
MAX_OBSERVATIONS = 12
MAX_SNIPPET = 160


class Observation(BaseModel):
    record: int = Field(description="One-based data record number, excluding the header.")
    label: str


class NeighborEvidence(BaseModel):
    text: str
    label: str
    record_count: int
    records: list[int]
    cosine_similarity: float


class Finding(BaseModel):
    reason: Literal["conflicting_labels", "neighbor_disagreement"]
    text: str
    observation_count: int
    observations: list[Observation]
    suggested_label: str | None
    neighbor_vote_share: float | None = Field(
        description="Weighted agreement among eligible neighbors. Null for exact-text conflicts."
    )
    evidence: list[NeighborEvidence]


class AuditPreview(BaseModel):
    input_records: int
    distinct_texts: int
    records_for_review: int
    embedding: Literal["tfidf"]
    neighbors: int
    min_similarity: float
    min_vote_share: float
    total_findings: int
    findings_returned: int
    findings: list[Finding]


def resolve_csv(root: Path, path: str) -> Path:
    relative = Path(path)
    windows_path = PureWindowsPath(path)
    if relative.anchor or windows_path.anchor or ".." in windows_path.parts or ":" in path:
        raise ToolError("Use a relative CSV path inside CLARITY_DATA_DIR.")
    if relative.suffix.lower() != ".csv":
        raise ToolError("The input must be a .csv file.")

    try:
        resolved = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise ToolError("The CSV could not be opened inside CLARITY_DATA_DIR.") from None
    if not resolved.is_relative_to(root):
        raise ToolError("Use a relative CSV path inside CLARITY_DATA_DIR.")
    if not resolved.is_file() or resolved.suffix.lower() != ".csv":
        raise ToolError("The input must resolve to a regular .csv file.")
    return resolved


def _snippet(value: str) -> str:
    return value if len(value) <= MAX_SNIPPET else value[:MAX_SNIPPET - 3] + "..."


def _bounded_finding(finding: dict) -> dict:
    observations = finding["observations"]
    suggested = finding["suggested_label"]
    return {
        **finding,
        "text": _snippet(finding["text"]),
        "observation_count": len(observations),
        "observations": [
            {**row, "label": _snippet(row["label"])} for row in observations[:MAX_OBSERVATIONS]
        ],
        "suggested_label": _snippet(suggested) if suggested is not None else None,
        "evidence": [
            {
                **example,
                "text": _snippet(example["text"]),
                "label": _snippet(example["label"]),
                "record_count": len(example["records"]),
                "records": example["records"][:MAX_OBSERVATIONS],
            }
            for example in finding["evidence"]
        ],
    }


def create_server(data_dir: Path) -> FastMCP:
    root = data_dir.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("CLARITY_DATA_DIR must be an existing directory.")
    server = FastMCP(
        "Clarity Engine",
        instructions=(
            "Audit a UTF-8 CSV chosen by the user from the configured data directory. "
            "Use findings as a human review queue. The server reads the file and returns "
            "matching examples without editing labels."
        ),
    )

    @server.tool(annotations=ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False,
    ))
    def audit_csv_labels(
        path: Annotated[str, Field(
            min_length=1,
            max_length=512,
            description="Relative path to a user-selected UTF-8 CSV inside CLARITY_DATA_DIR.",
        )],
        max_findings: Annotated[int, Field(
            ge=1,
            le=MAX_FINDINGS,
            description="Maximum number of findings to return. Summary counts cover the full file.",
        )] = 20,
    ) -> AuditPreview:
        """Flag conflicting and likely incorrect labels in one text-and-label CSV.

        Returns counts, observed labels, supporting text excerpts and weighted neighbour
        votes. Exact-text conflicts come first. Suggestions require human review. The
        input limit is 2 MiB and 5,000 records. Processing uses local character TF-IDF.
        """
        source = resolve_csv(root, path)
        try:
            if source.stat().st_size > MAX_BYTES:
                raise ToolError("The CSV exceeds 2 MiB. Audit a smaller export.")
            records = read_records(source, max_records=MAX_RECORDS)
        except OSError:
            raise ToolError("The CSV could not be read inside CLARITY_DATA_DIR.") from None
        except UnicodeError:
            raise ToolError("Save the input CSV as UTF-8 and retry.") from None
        except (csv.Error, ValueError) as error:
            raise ToolError(str(error)) from None

        report = audit_labels(records)
        findings = report["findings"]
        preview = [_bounded_finding(finding) for finding in findings[:max_findings]]
        return AuditPreview.model_validate({
            **report,
            "total_findings": len(findings),
            "findings_returned": len(preview),
            "findings": preview,
        })

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=os.environ.get("CLARITY_DATA_DIR"),
        help="directory that contains readable CSV inputs (default: CLARITY_DATA_DIR)",
    )
    args = parser.parse_args()
    if args.data_dir is None:
        parser.error("Set CLARITY_DATA_DIR or pass --data-dir.")
    try:
        server = create_server(args.data_dir)
    except (OSError, RuntimeError, ValueError):
        parser.error("CLARITY_DATA_DIR must be an existing directory.")
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
