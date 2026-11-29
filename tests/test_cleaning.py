from __future__ import annotations

import numpy as np

import clarity_engine as ce


def test_the_dataset_is_the_same_on_every_call() -> None:
    a = ce.build_dataset()
    b = ce.build_dataset()
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)


def test_the_corruption_numbers_the_readme_states() -> None:
    texts, true_y, obs_y, picked = ce.build_dataset()
    wrong = obs_y != true_y
    assert len(texts) == 930
    assert len(set(texts.tolist())) == 336  # why neighbours tie so often
    assert wrong.sum() == 389  # 41.8%
    assert picked.sum() == 470  # 50.5% picked; the old, misleading figure
    # Picked rows that drew their own label back are not corrupted.
    assert (picked & ~wrong).sum() == 81


def test_label_report_counts_only_labels_that_are_actually_wrong() -> None:
    true_y = np.array([0, 0, 1, 1, 2, 2])
    obs_y = np.array([0, 1, 1, 0, 2, 2])  # rows 1 and 3 are wrong
    corrected = np.array([0, 0, 1, 1, 1, 2])  # fixes both, breaks row 4
    r = ce.label_report(true_y, obs_y, corrected)
    assert r["n_corrupted"] == 2 and r["n_recovered"] == 2
    assert r["n_broken"] == 1 and r["n_clean"] == 4
    assert r["accuracy_before"] == 4 / 6 and r["accuracy_after"] == 5 / 6


def test_neighbour_voting_overrules_an_isolated_wrong_label() -> None:
    rng = np.random.default_rng(0)
    centres = np.eye(3, 8) * 5
    X = np.vstack([c + 0.1 * rng.standard_normal((20, 8)) for c in centres])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.repeat([0, 1, 2], 20)
    noisy = y.copy()
    noisy[[3, 25, 47]] = [1, 2, 0]  # one wrong label in each cluster
    corrected, confidence, votes = ce.semantic_consensus(X, noisy, k=10)
    assert np.array_equal(corrected, y)
    assert np.allclose(votes.sum(axis=1), 1.0, atol=1e-6)
    assert confidence.min() > 0.5


def test_grouped_evaluation_cleans_only_training_labels(monkeypatch) -> None:
    texts, true_y, obs_y, _ = ce.build_dataset()
    rng = np.random.default_rng(0)
    embeddings = np.eye(len(ce.INTENTS))[true_y]
    embeddings += rng.normal(scale=0.01, size=embeddings.shape)
    original_consensus = ce.semantic_consensus
    cleaning_inputs = []

    def record_consensus(rows, labels, k):
        cleaning_inputs.append((rows, labels))
        return original_consensus(rows, labels, k=k)

    monkeypatch.setattr(ce, "semantic_consensus", record_consensus)
    result = ce.run_grouped(embeddings)
    assert set(texts[result["tr"]]).isdisjoint(texts[result["te"]])
    assert len(result["tr"]) + len(result["te"]) == len(texts)
    (cleaned_rows, cleaned_labels), = cleaning_inputs
    assert np.array_equal(cleaned_rows, embeddings[result["tr"]])
    assert np.array_equal(cleaned_labels, obs_y[result["tr"]])
    assert set(result["accuracy"]) == {"raw", "corrected", "gated"}
