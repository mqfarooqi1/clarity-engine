"""Audit labels in a local text CSV and write suggestions for human review."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class LabelRecord:
    record: int
    text: str
    label: str


def read_records(path: Path, *, max_records: int | None = None) -> list[LabelRecord]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if not {"text", "label"}.issubset(fields):
            raise ValueError("CSV requires 'text' and 'label' columns")
        if len(fields) != len(set(fields)):
            raise ValueError("CSV column names must be unique")

        records = []
        for number, row in enumerate(reader, start=1):
            if max_records is not None and number > max_records:
                raise ValueError(f"CSV exceeds the limit of {max_records} records")
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV record {number} has the wrong number of fields")
            text, label = row["text"].strip(), row["label"].strip()
            if not text or not label:
                raise ValueError(f"CSV record {number} has an empty text or label")
            records.append(LabelRecord(number, text, label))
    return records


def _vectorize(texts: list[str], method: str):
    if method == "minilm":
        from embeddings import embed

        return embed(texts)
    return TfidfVectorizer(analyzer="char", ngram_range=(1, 4)).fit_transform(texts)


def _observations(records: list[LabelRecord]) -> list[dict]:
    return [{"record": record.record, "label": record.label} for record in records]


def _neighbor_findings(
    groups: dict[str, list[LabelRecord]],
    *,
    neighbors: int,
    min_similarity: float,
    min_vote_share: float,
    embedding: str,
) -> list[dict]:
    if len(groups) < 3:
        return []

    texts = sorted(groups)
    labels = [groups[text][0].label for text in texts]
    vectors = _vectorize(texts, embedding)
    search = NearestNeighbors(n_neighbors=min(neighbors, len(texts) - 1), metric="cosine")
    search.fit(vectors)
    # With no query matrix, sklearn excludes each fitted row from its own results.
    distances, indices = search.kneighbors()

    findings = []
    for current, (near_distances, near_indices) in enumerate(zip(distances, indices, strict=True)):
        votes: dict[str, float] = defaultdict(float)
        support: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for distance, neighbor in zip(near_distances, near_indices, strict=True):
            similarity = min(1.0, 1.0 - float(distance))
            if similarity <= 0 or similarity < min_similarity:
                continue
            label = labels[neighbor]
            votes[label] += similarity
            support[label].append((similarity, texts[neighbor]))

        if not votes:
            continue
        ordered = sorted(votes, key=votes.__getitem__, reverse=True)
        winner = ordered[0]
        if len(ordered) > 1 and math.isclose(votes[winner], votes[ordered[1]], rel_tol=1e-6):
            continue
        share = votes[winner] / sum(votes.values())
        if winner == labels[current] or share < min_vote_share or len(support[winner]) < 2:
            continue

        text = texts[current]
        examples = sorted(support[winner], key=lambda item: (-item[0], item[1]))[:3]
        findings.append({
            "reason": "neighbor_disagreement",
            "text": text,
            "observations": _observations(groups[text]),
            "suggested_label": winner,
            "neighbor_vote_share": share,
            "evidence": [
                {
                    "text": example,
                    "label": winner,
                    "records": [row.record for row in groups[example]],
                    "cosine_similarity": similarity,
                }
                for similarity, example in examples
            ],
        })
    return sorted(findings, key=lambda finding: (-finding["neighbor_vote_share"], finding["text"]))


def audit_labels(
    records: list[LabelRecord],
    *,
    neighbors: int = 15,
    min_similarity: float = 0.35,
    min_vote_share: float = 0.60,
    embedding: str = "tfidf",
) -> dict:
    if neighbors < 2:
        raise ValueError("--neighbors must be at least 2")
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("--min-similarity must be between 0 and 1")
    if not 0.5 <= min_vote_share <= 1.0:
        raise ValueError("--min-vote-share must be between 0.5 and 1")

    groups: dict[str, list[LabelRecord]] = defaultdict(list)
    for record in records:
        groups[record.text].append(record)

    unambiguous = {}
    conflicts = []
    for text, group in groups.items():
        if len({record.label for record in group}) == 1:
            unambiguous[text] = group
            continue
        conflicts.append({
            "reason": "conflicting_labels",
            "text": text,
            "observations": _observations(group),
            "suggested_label": None,
            "neighbor_vote_share": None,
            "evidence": [],
        })

    suggestions = _neighbor_findings(
        unambiguous,
        neighbors=neighbors,
        min_similarity=min_similarity,
        min_vote_share=min_vote_share,
        embedding=embedding,
    )
    findings = conflicts + suggestions
    return {
        "input_records": len(records),
        "distinct_texts": len(groups),
        "records_for_review": sum(len(finding["observations"]) for finding in findings),
        "embedding": embedding,
        "neighbors": neighbors,
        "min_similarity": min_similarity,
        "min_vote_share": min_vote_share,
        "findings": findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 CSV with text and label columns")
    parser.add_argument("--output", required=True, type=Path, help="path to a new JSON report")
    parser.add_argument("--embedding", choices=("tfidf", "minilm"), default="tfidf")
    parser.add_argument("--neighbors", type=int, default=15)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    parser.add_argument("--min-vote-share", type=float, default=0.60)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        report = audit_labels(
            read_records(args.input),
            neighbors=args.neighbors,
            min_similarity=args.min_similarity,
            min_vote_share=args.min_vote_share,
            embedding=args.embedding,
        )
        serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
    except (OSError, ValueError, csv.Error, ImportError) as error:
        parser.error(str(error))

    count = report["records_for_review"]
    print(f"Flagged {count} records for review. Report written to {args.output}")


if __name__ == "__main__":
    main()

