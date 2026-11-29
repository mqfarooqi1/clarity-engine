"""The numbers the README reports, re-run with the real embedding model.

Results that depend on k-NN ties are checked as the README states them - a
median within about a point, "30 of 30", "about half" - because the last bits
of the embeddings can differ between processors, and those bits decide ties.
Results that don't depend on ties are checked exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

import clarity_engine as ce
import conformal_demo as cd
import distill_demo as dd
from embeddings import embed

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def stab() -> dict:
    return ce.stability()


def median(stab: dict, key: str) -> float:
    return float(np.median(stab[key]) * 100)


def test_the_label_table(stab: dict) -> None:
    assert median(stab, "recovered") == pytest.approx(85.6, abs=1.0)
    assert median(stab, "broken") == pytest.approx(7.7, abs=1.0)
    assert median(stab, "accuracy_after") == pytest.approx(89.5, abs=1.0)


def test_the_accuracy_table(stab: dict) -> None:
    assert median(stab, "raw") == pytest.approx(84.1, abs=1.0)
    assert median(stab, "corrected") == pytest.approx(91.4, abs=1.0)
    assert median(stab, "gated") == pytest.approx(91.2, abs=1.5)


def test_cleaning_wins_every_time_and_the_gate_does_not(stab: dict) -> None:
    assert stab["corrected_beats_raw"] >= 28
    assert 8 <= stab["gated_beats_corrected"] <= 22  # "about half"
    assert np.ptp(stab["gated"]) * 100 > 4  # it swings by several points


def test_many_rows_sit_on_the_gate() -> None:
    r = ce.run()
    assert int((np.abs(r["confidence"] - 0.6) < 0.005).sum()) == pytest.approx(116, abs=15)


@pytest.fixture(scope="module")
def distill_inputs():
    texts, y, *_ = ce.build_dataset()
    return embed(texts), y


def test_the_distillation_numbers(distill_inputs) -> None:
    X, y = distill_inputs
    r = dd.distill(X, y)
    assert r["teacher"] * 100 == pytest.approx(94.4, abs=1.0)
    assert r["teacher_params"] // r["student_params"] == 42
    assert max(r["hard"], r["soft"]) / r["teacher"] == pytest.approx(0.97, abs=0.015)


def test_soft_labels_do_not_win(distill_inputs) -> None:
    X, y = distill_inputs
    p = dd.paired(X, y)
    assert p["mean"] * 100 == pytest.approx(-0.49, abs=0.4)
    assert p["soft_wins"] < p["splits"] / 2


def test_the_conformal_table() -> None:
    r = cd.run()
    assert r["top1"] * 100 == pytest.approx(95.3, abs=1.0)
    for row, (never, textbook) in zip(r["rows"], [(98.0, 81.2), (98.6, 90.3), (99.3, 95.9)],
                                      strict=True):
        assert row["practical"]["coverage"] * 100 == pytest.approx(never, abs=1.0)
        assert row["textbook"]["coverage"] * 100 == pytest.approx(textbook, abs=1.0)
        # never-empty coverage cannot drop below top-1 accuracy
        assert row["practical"]["coverage"] >= r["top1"] - 1e-9
