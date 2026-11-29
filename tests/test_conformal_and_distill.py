from __future__ import annotations

import numpy as np
import pytest

import conformal_demo as cd
import distill_demo as dd


def calibrated(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities and labels drawn from them: a perfectly calibrated model."""
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.ones(5) * 0.6, size=n)
    labels = np.array([rng.choice(5, p=p) for p in probs])
    return probs, labels


def test_never_empty_sets_are_never_empty_and_the_textbook_ones_can_be() -> None:
    probs, _ = calibrated(400, 0)
    assert all(cd.prediction_sets(probs, qhat=0.05, allow_empty=False))
    assert not all(cd.prediction_sets(probs, qhat=0.05, allow_empty=True))


def test_sets_follow_the_probability_ranking() -> None:
    probs, _ = calibrated(200, 1)
    for p, s in zip(probs, cd.prediction_sets(probs, qhat=0.8), strict=True):
        assert s == list(np.argsort(-p)[:len(s)])


def test_the_textbook_rule_meets_its_target_on_average() -> None:
    """The guarantee itself, offline: averaged over the random tie-breaks."""
    cd._rng = np.random.default_rng(0)
    cal_p, cal_y = calibrated(1000, 2)
    test_p, test_y = calibrated(1000, 3)
    for alpha in (0.2, 0.1):
        cov = []
        for _ in range(20):
            qh = cd.qhat_for_alpha(cd.aps_scores(cal_p, cal_y), alpha)
            sets = cd.prediction_sets(test_p, qh, allow_empty=True)
            cov.append(np.mean([test_y[i] in sets[i] for i in range(len(test_y))]))
        assert np.mean(cov) == pytest.approx(1 - alpha, abs=0.02)


def test_the_finite_sample_quantile() -> None:
    scores = np.linspace(0, 1, 9)
    # ceil((9 + 1) * 0.9) / 9 = 1.0, the largest score
    assert cd.qhat_for_alpha(scores, 0.1) == 1.0


def test_students_from_the_same_seed_start_identical() -> None:
    a, b = dd.TinyStudent(4, 3, seed=5), dd.TinyStudent(4, 3, seed=5)
    assert np.array_equal(a.W, b.W)
    assert a.n_params == 4 * 3 + 3


def test_a_student_learns_separable_data_from_soft_or_hard_targets() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(m, 0.3, (40, 2)) for m in ((-2, 0), (2, 0), (0, 2.5))])
    y = np.repeat([0, 1, 2], 40)
    hard = dd.one_hot(y, 3)
    soft = 0.8 * hard + 0.2 / 3
    for targets in (hard, soft):
        student = dd.TinyStudent(2, 3, seed=1).fit(X, targets, epochs=100)
        assert (student.predict(X) == y).mean() > 0.95
