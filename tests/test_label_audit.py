from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "label_audit.py"


def write_dataset(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("text", "label"))
        writer.writerows(rows)


def run_audit(source, report):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(source), "--output", str(report)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_cli_reports_conflicts_and_ranked_suggestions_without_changing_input(tmp_path):
    source = tmp_path / "tickets.csv"
    report = tmp_path / "audit.json"
    write_dataset(
        source,
        [
            ("Card charged twice, for my monthly subscription\nPlease review.", "shipping"),
            ("Card charged twice, for my monthly subscription", "billing"),
            ("Card was charged twice, for my monthly subscription", "billing"),
            ("The package arrived late after delivery", "shipping"),
            ("Please cancel my plan", "billing"),
            ("Please cancel my plan", "cancellation"),
            ("Please cancel my plan", "billing"),
        ],
    )
    original = source.read_bytes()

    result = run_audit(source, report)

    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == original
    audit = json.loads(report.read_text(encoding="utf-8"))
    assert audit["input_records"] == 7
    assert audit["distinct_texts"] == 5
    conflict, suggestion = audit["findings"]
    assert conflict["reason"] == "conflicting_labels"
    assert conflict["observations"] == [
        {"record": 5, "label": "billing"},
        {"record": 6, "label": "cancellation"},
        {"record": 7, "label": "billing"},
    ]
    assert conflict["suggested_label"] is None
    assert suggestion["reason"] == "neighbor_disagreement"
    assert suggestion["observations"] == [{"record": 1, "label": "shipping"}]
    assert suggestion["suggested_label"] == "billing"
    assert {tuple(item["records"]) for item in suggestion["evidence"]} == {(2,), (3,)}
    assert 0.60 <= suggestion["neighbor_vote_share"] <= 1.0


def test_cli_rejects_report_path_that_is_the_input_csv(tmp_path):
    source = tmp_path / "tickets.csv"
    write_dataset(source, [("Card charged twice", "billing")])
    original = source.read_bytes()

    result = run_audit(source, source)

    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("csv_text", "expected_error"),
    [
        ("message,label\nHello,billing\n", "requires 'text' and 'label'"),
        ("text,label\nHello,\n", "record 1"),
    ],
)
def test_cli_rejects_invalid_csv_without_creating_a_report(tmp_path, csv_text, expected_error):
    source = tmp_path / "tickets.csv"
    report = tmp_path / "audit.json"
    source.write_text(csv_text, encoding="utf-8")

    result = run_audit(source, report)

    assert result.returncode != 0
    assert expected_error in result.stderr
    assert not report.exists()


def test_repeated_text_casts_one_vote_and_a_tied_vote_abstains(monkeypatch):
    import numpy as np

    import label_audit as audit

    row = audit.LabelRecord
    records = [
        row(1, "query", "observed"),
        row(2, "duplicate", "label-a"),
        row(3, "duplicate", "label-a"),
        row(4, "another duplicate", "label-b"),
    ]
    monkeypatch.setattr(audit, "_vectorize", lambda texts, method: np.ones((len(texts), 2)))

    result = audit.audit_labels(records, min_vote_share=0.5)

    assert result["findings"] == []


def test_minilm_uses_the_shared_embedding_function_without_duplicate_inputs(monkeypatch):
    import numpy as np

    import embeddings
    import label_audit as audit

    embedded_texts = []

    def fake_embed(texts):
        embedded_texts.extend(texts)
        return np.ones((len(texts), 2))

    monkeypatch.setattr(embeddings, "embed", fake_embed)
    records = [
        audit.LabelRecord(1, "A", "billing"),
        audit.LabelRecord(2, "A", "billing"),
        audit.LabelRecord(3, "B", "billing"),
        audit.LabelRecord(4, "C", "shipping"),
    ]

    result = audit.audit_labels(records, embedding="minilm")

    assert embedded_texts == ["A", "B", "C"]
    (finding,) = result["findings"]
    assert finding["observations"] == [{"record": 4, "label": "shipping"}]
    assert finding["suggested_label"] == "billing"

