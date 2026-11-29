"""
Conformal prediction: return a label set with a coverage guarantee.

A plain classifier gives one label and a confidence number that's often poorly
calibrated. Conformal prediction instead returns a set of labels with a
distribution-free guarantee — the true label is in the set at least (1 - alpha)
of the time — for any underlying model. Easy rows get a one-element set; vague
ones get two or three, which is a useful "send this to a human" signal.

Method (split conformal with randomised APS):
  1. Fit a classifier; hold out a calibration set it didn't train on.
  2. For each calibration row, sort class probabilities high->low and sum down to
     the true class; that cumulative mass (with a random tie-break) is the score.
  3. q-hat = the (1 - alpha) quantile of those scores.
  4. For a new row, add classes high->low until cumulative prob reaches q-hat,
     with a randomised rule on the boundary class to keep the set small.

Two versions of step 4, and the difference is the lesson:

  - The textbook rule lands right on the target coverage. It gets there partly
    by sometimes returning an EMPTY set - when even the top class's probability
    is below q-hat - which is a strange answer to hand a person.
  - The practical rule never returns an empty set: the top class is always
    kept. The guarantee still holds, but coverage can then never fall below the
    classifier's own top-1 accuracy. This classifier is about 95% accurate, so
    at an 80% or 90% target the sets over-cover heavily - not because accuracy
    makes small sets enough, but because they are not allowed to be empty.

The script prints both side by side.

    pip install -r requirements.txt
    python conformal_demo.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from clarity_engine import INTENTS, build_dataset
from embeddings import embed

BG, FG, GRID = "#0d1117", "#e6edf3", "#21262d"
PALETTE = ["#f5c542", "#4cc9f0", "#f72585", "#52b788"]
FIGURE = Path(__file__).resolve().parent / "visuals" / "5_conformal.png"
ALPHAS = [0.20, 0.10, 0.05]

_rng = np.random.default_rng(0)


def aps_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Randomised APS calibration score: prob mass ranked above the true class,
    plus a uniform fraction of the true class's own mass."""
    order = np.argsort(-probs, axis=1)
    scores = np.empty(len(probs))
    for i in range(len(probs)):
        cum_before = 0.0
        for c in order[i]:
            if c == labels[i]:
                scores[i] = cum_before + _rng.random() * probs[i, c]
                break
            cum_before += probs[i, c]
    return scores


def qhat_for_alpha(cal_scores: np.ndarray, alpha: float) -> float:
    """Conformal quantile with the finite-sample (n+1) correction."""
    n = len(cal_scores)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(cal_scores, level, method="higher"))


def prediction_sets(probs: np.ndarray, qhat: float,
                    allow_empty: bool = False) -> list[list[int]]:
    """Randomised APS set: add classes high->low until cumulative prob reaches
    q-hat, then drop the boundary class with the right probability so the set is
    as small as the guarantee allows.

    allow_empty=True is the textbook rule: the boundary class may be dropped
    even when it is the only one, leaving an empty set. allow_empty=False always
    keeps the top class.
    """
    order = np.argsort(-probs, axis=1)
    sets = []
    for i in range(len(probs)):
        cum, s = 0.0, []
        for c in order[i]:
            s.append(int(c))
            cum += probs[i, c]
            if cum >= qhat:
                # boundary randomisation: maybe drop the class that crossed
                if (len(s) > 1 or allow_empty) and \
                        _rng.random() <= (cum - qhat) / probs[i, c]:
                    s.pop()
                break
        sets.append(s)
    return sets


DRAWS = 200


def run(draws: int = DRAWS) -> dict:
    """Fit, calibrate, and measure coverage under both rules. No output.

    The guarantee is about the average over the random tie-breaks, and with a
    couple of hundred test messages a single draw can land several points away
    from the target either way. So coverage is averaged over `draws` draws; the
    example sets come from the first.
    """
    global _rng
    _rng = np.random.default_rng(0)

    texts, y, _obs, _flip = build_dataset()
    X = embed(texts)

    # Three-way split: train the model / calibrate conformal / test coverage.
    idx = np.arange(len(texts))
    tr, rest = train_test_split(idx, test_size=0.5, random_state=0, stratify=y)
    cal, te = train_test_split(rest, test_size=0.5, random_state=0, stratify=y[rest])

    clf = LogisticRegression(max_iter=3000, C=5.0).fit(X[tr], y[tr])
    cal_probs = clf.predict_proba(X[cal])
    test_probs = clf.predict_proba(X[te])
    y_te = y[te]

    rules = (("practical", False), ("textbook", True))
    tally = {(a, rule): {"coverage": [], "size": [], "empty": []}
             for a in ALPHAS for rule, _ in rules}
    first: dict = {}
    for d in range(draws):
        cal_scores = aps_scores(cal_probs, y[cal])
        for a in ALPHAS:
            qh = qhat_for_alpha(cal_scores, a)
            for rule, allow in rules:
                sets = prediction_sets(test_probs, qh, allow_empty=allow)
                t = tally[(a, rule)]
                t["coverage"].append(np.mean([y_te[i] in sets[i] for i in range(len(te))]))
                t["size"].append(np.mean([len(s) for s in sets]))
                t["empty"].append(np.mean([len(s) == 0 for s in sets]))
                if d == 0:
                    first[(a, rule)] = sets

    rows = []
    for a in ALPHAS:
        row = {"target": 1 - a}
        for rule, _ in rules:
            t = tally[(a, rule)]
            row[rule] = {k: float(np.mean(v)) for k, v in t.items()}
            row[rule]["sets"] = first[(a, rule)]
            row[rule]["sizes"] = [len(s) for s in first[(a, rule)]]
        rows.append(row)
    return {"rows": rows, "top1": float((test_probs.argmax(axis=1) == y_te).mean()),
            "texts": texts, "te": te, "n_cal": len(cal), "n_test": len(te),
            "draws": draws}


def save_figure(r: dict, path: Path = FIGURE) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=BG)

    ax1.set_facecolor(BG)
    targets = [row["target"] for row in r["rows"]]
    ax1.plot([0.75, 1.0], [0.75, 1.0], "--", color=GRID, lw=1.5, label="target (y = x)")
    ax1.axhline(r["top1"], color=PALETTE[2], lw=1, ls=":",
                label=f"top-1 accuracy ({r['top1']:.0%})")
    for rule, colour in (("practical", PALETTE[0]), ("textbook", PALETTE[1])):
        cov = [row[rule]["coverage"] for row in r["rows"]]
        name = "never empty" if rule == "practical" else "textbook (may be empty)"
        ax1.plot(targets, cov, "o-", color=colour, ms=10, lw=2, label=name,
                 markeredgecolor="white")
        for t, c in zip(targets, cov, strict=True):
            ax1.annotate(f"{c:.0%}", (t, c), color=FG, fontsize=9,
                         xytext=(6, -12), textcoords="offset points")
    ax1.set_title("Coverage against target: the textbook rule tracks it;\n"
                  "never-empty sets cannot fall below top-1 accuracy",
                  color=FG, fontsize=12, fontweight="bold", loc="left")
    ax1.set_xlabel("target coverage (1 - alpha)", color=FG)
    ax1.set_ylabel("achieved coverage on test", color=FG)
    ax1.tick_params(colors=FG)
    leg = ax1.legend(framealpha=0.15, fontsize=9)
    for t in leg.get_texts():
        t.set_color(FG)
    for s in ax1.spines.values():
        s.set_color(GRID)

    ax2.set_facecolor(BG)
    sizes = r["rows"][1]["practical"]["sizes"]  # 90% target, never-empty sets
    bins = np.arange(0.5, max(sizes) + 1.5, 1)
    ax2.hist(sizes, bins=bins, color=PALETTE[1], alpha=0.9, rwidth=0.85)
    ax2.set_title("Prediction-set sizes at a 90% target (never-empty rule)\n"
                  "(1 = confident,  >=2 = vague)",
                  color=FG, fontsize=12, fontweight="bold", loc="left")
    ax2.set_xlabel("labels in the prediction set", color=FG)
    ax2.set_ylabel("messages", color=FG)
    ax2.set_xticks(range(1, max(sizes) + 1))
    ax2.tick_params(colors=FG)
    for s in ax2.spines.values():
        s.set_color(GRID)

    fig.suptitle("CONFORMAL PREDICTION  —  honest uncertainty with a coverage guarantee",
                 color=PALETTE[0], fontsize=15, fontweight="bold", x=0.012, ha="left")
    fig.subplots_adjust(top=0.80)  # room for the two-line panel titles
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    print("Building dataset and embedding messages...")
    r = run()

    print(f"\nThe classifier's top-1 accuracy on the {r['n_test']} test messages: "
          f"{r['top1']:.1%}\n")
    print(f"=========  CONFORMAL COVERAGE, mean of {r['draws']} random draws  =========")
    print("  target | never empty: coverage, set size | textbook: coverage, size, empty")
    for row in r["rows"]:
        p, t = row["practical"], row["textbook"]
        print(f"   {row['target']:.0%}   |        {p['coverage']:6.1%}   {p['size']:.2f}"
              f"          |      {t['coverage']:6.1%}  {t['size']:.2f}  {t['empty']:5.1%}")
    print("=========================================================\n")

    sets = r["rows"][1]["practical"]["sets"]
    texts, te = r["texts"], r["te"]
    names = list(INTENTS)
    singles = [i for i in range(len(te)) if len(sets[i]) == 1]
    multis = [i for i in range(len(te)) if len(sets[i]) >= 2]
    print("Confident messages get a SINGLE-label set (90% target, never empty):")
    for i in singles[:3]:
        print(f'   "{texts[te[i]]}"  ->  {{{", ".join(names[c] for c in sets[i])}}}')
    print("\nVague messages get a MULTI-label set (route these to a human):")
    for i in multis[:3]:
        print(f'   "{texts[te[i]]}"  ->  {{{", ".join(names[c] for c in sets[i])}}}')
    print()

    path = save_figure(r)
    print(f"Saved {path}. Done.")


if __name__ == "__main__":
    main()
