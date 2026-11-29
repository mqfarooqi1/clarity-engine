"""
A small knowledge-distillation experiment: big teacher -> tiny student.

The motivation, when it applies: you can't serve a large/expensive model on
every request, so you use it once, offline, to label a pool of data with soft
probabilities, then train a small student to imitate it. The student is cheap to
serve and usually close to the teacher in accuracy.

That part holds up here: a 45-parameter student gets within a few points of a
1,925-parameter teacher.

The textbook claim is that soft labels (a full distribution) beat hard labels
(an argmax) because they carry inter-class information. It does not hold up
here. An earlier version of this script seemed to show it, by 0.4 points on one
split - one test message - with the two students starting from different
random weights. Compared fairly, each pair starting from the same weights, over
30 different splits, the soft-label student is *worse* on average, and wins
only a minority of the splits. The script prints that comparison.

To keep this runnable with no API key, the "teacher" is a logistic regression on
the full 384-d embeddings — a stand-in for the expensive model. The student is a
tiny linear softmax on 8-d compressed features.

    pip install -r requirements.txt
    python distill_demo.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Reuse the same messy-dataset generator and intents as the main pipeline.
from clarity_engine import INTENTS, build_dataset
from embeddings import embed

BG, FG, GRID = "#0d1117", "#e6edf3", "#21262d"
PALETTE = ["#f5c542", "#4cc9f0", "#52b788"]
N_CLASSES = len(INTENTS)
STUDENT_DIM = 8
DISTILL_T = 4.0
FIGURE = Path(__file__).resolve().parent / "visuals" / "4_distillation.png"


# --------------------------------------------------------------------------
# A tiny from-scratch softmax classifier that can train on SOFT targets
# (a full probability distribution per row), not just hard one-hot labels.
# --------------------------------------------------------------------------
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TinyStudent:
    """Linear softmax head — trainable on soft OR hard targets via cross-entropy.

    `seed` fixes both the starting weights and the shuffling, so two students
    built with the same seed differ only in what they are trained on.
    """

    def __init__(self, n_in, n_out, seed=11):
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.standard_normal((n_in, n_out)) * 0.01
        self.b = np.zeros((1, n_out))

    @property
    def n_params(self):
        return self.W.size + self.b.size

    def fit(self, X, target_dist, epochs=300, lr=0.5, batch=64):
        """target_dist: (N, C) probability rows (soft) or one-hot rows (hard)."""
        n = X.shape[0]
        for _ in range(epochs):
            order = self.rng.permutation(n)
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, qb = X[idx], target_dist[idx]
                p = softmax(xb @ self.W + self.b)
                # gradient of cross-entropy CE(q, p) wrt logits is (p - q)
                dz = (p - qb) / len(idx)
                self.W -= lr * (xb.T @ dz)
                self.b -= lr * dz.sum(axis=0, keepdims=True)
        return self

    def predict(self, X):
        return softmax(X @ self.W + self.b).argmax(axis=1)


def one_hot(labels, c):
    m = np.zeros((labels.size, c))
    m[np.arange(labels.size), labels] = 1
    return m


def distill(X, y, split_seed=0, init_seed=11) -> dict:
    """Teacher, then a hard-label and a soft-label student from the same start."""
    # A clean held-out test set nobody trains on.
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25,
                              random_state=split_seed, stratify=y)

    # TEACHER: big, accurate, expensive (full 384-d embeddings). It labels the
    # training pool with SOFT probabilities - the knowledge we distil.
    teacher = LogisticRegression(max_iter=3000, C=6.0).fit(X[tr], y[tr])

    # Temperature-soften the teacher's logits (Hinton distillation), which
    # spreads probability onto the runner-up classes - the "dark knowledge" a
    # hard argmax label throws away.
    soft_targets = softmax(teacher.decision_function(X[tr]) / DISTILL_T)
    hard_targets = one_hot(teacher.predict(X[tr]), N_CLASSES)

    # STUDENT: tiny and fast, on 8-d compressed features, so it is genuinely
    # capacity-limited - the regime where soft labels are supposed to help.
    pca = PCA(n_components=STUDENT_DIM, random_state=0).fit(X[tr])
    Xs_tr, Xs_te = pca.transform(X[tr]), pca.transform(X[te])
    soft = TinyStudent(STUDENT_DIM, N_CLASSES, seed=init_seed).fit(Xs_tr, soft_targets)
    hard = TinyStudent(STUDENT_DIM, N_CLASSES, seed=init_seed).fit(Xs_tr, hard_targets)

    return {
        "teacher": accuracy_score(y[te], teacher.predict(X[te])),
        "hard": accuracy_score(y[te], hard.predict(Xs_te)),
        "soft": accuracy_score(y[te], soft.predict(Xs_te)),
        "teacher_params": teacher.coef_.size + teacher.intercept_.size,
        "student_params": soft.n_params,
        "n_test": len(te),
    }


def paired(X, y, splits=30) -> dict:
    """Soft minus hard over many splits, each pair from the same start."""
    diffs = np.array([(r := distill(X, y, split_seed=s, init_seed=s))["soft"] - r["hard"]
                      for s in range(splits)])
    sd = diffs.std(ddof=1)
    half = 1.96 * sd / np.sqrt(splits)
    return {"mean": float(diffs.mean()), "sd": float(sd),
            "ci": (float(diffs.mean() - half), float(diffs.mean() + half)),
            "soft_wins": int((diffs > 0).sum()), "ties": int((diffs == 0).sum()),
            "hard_wins": int((diffs < 0).sum()), "splits": splits}


def save_figure(r: dict, path: Path = FIGURE) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=BG)
    ax.set_facecolor(BG)
    names = ["Teacher\n(big, 384-d)", f"Student HARD\n(tiny, {STUDENT_DIM}-d)",
             f"Student SOFT\n(tiny, {STUDENT_DIM}-d)"]
    vals = [r["teacher"], r["hard"], r["soft"]]
    bars = ax.bar(names, vals, color=PALETTE)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}",
                ha="center", color=FG, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("Knowledge distillation: a tiny student nearly matches a big teacher.\n"
                 "Soft labels did not help it here.",
                 color=FG, fontsize=13, fontweight="bold", loc="left")
    ax.tick_params(colors=FG)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    print("Building dataset and embedding messages...")
    texts, true_y, _obs_y, _flip = build_dataset()
    X = embed(texts)

    print("Training the teacher, then two students from the same starting weights...")
    r = distill(X, true_y)
    print("\n==================  DISTILLATION RESULTS  ==================")
    print(f"  TEACHER  (384-d, {r['teacher_params']:>5} params): {r['teacher']:.1%}")
    print(f"  STUDENT  on HARD labels ({STUDENT_DIM}-d, {r['student_params']:>3} params): "
          f"{r['hard']:.1%}")
    print(f"  STUDENT  on SOFT labels ({STUDENT_DIM}-d, {r['student_params']:>3} params): "
          f"{r['soft']:.1%}")
    print(f"  --> the student keeps {max(r['hard'], r['soft']) / r['teacher']:.0%} of the "
          f"teacher's accuracy at {r['teacher_params'] // r['student_params']}x fewer params")
    print(f"  (one split of {r['n_test']} test messages: one message is "
          f"{1 / r['n_test']:.1%})")

    print("\nSoft vs hard labels, fairly: 30 splits, each pair from the same start...")
    p = paired(X, true_y)
    print(f"  soft minus hard: mean {p['mean'] * 100:+.2f} points, "
          f"95% CI [{p['ci'][0] * 100:+.2f}, {p['ci'][1] * 100:+.2f}]")
    print(f"  soft better in {p['soft_wins']}, tied in {p['ties']}, "
          f"hard better in {p['hard_wins']} of {p['splits']}")
    print("============================================================\n")

    path = save_figure(r)
    print(f"Saved {path}. Done.")


if __name__ == "__main__":
    main()
