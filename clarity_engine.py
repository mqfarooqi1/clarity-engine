"""
Label cleaning by similarity-weighted k-NN voting, then training on the result.

The idea: a single label is noisy, but meaning is more stable. Embed each
message, find its nearest neighbours, and let them vote on the label (weighted
by cosine similarity). Random label noise scatters across classes while the true
class stays the plurality, so the vote tends to recover the right label. Rows
where the neighbourhood disagrees get flagged as low-confidence.

This is basically label propagation / a soft k-NN smoother — nothing novel, but
easy to inspect. To check whether it helps, we train a classifier on the raw
noisy labels vs. the corrected labels and score both on a clean held-out set.

Everything runs on a synthetic dataset with uniform random label noise (the
friendly case). For real data, swap the generator for a loader and the exact
k-NN for an ANN index; see README.md and ADVANCED.md.

    pip install -r requirements.txt
    python clarity_engine.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, train_test_split  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from embeddings import embed  # noqa: E402

SEED = 7
rng = np.random.default_rng(SEED)

# ---- look & feel ----------------------------------------------------------
BG, FG, GRID = "#0d1117", "#e6edf3", "#21262d"
PALETTE = ["#f5c542", "#4cc9f0", "#f72585", "#52b788", "#b07cf7"]  # one per intent
OUT = Path(__file__).resolve().parent / "visuals"

# ---- the five intents we want to recover ----------------------------------
INTENTS = ["billing", "technical", "shipping", "cancellation", "praise"]


# --------------------------------------------------------------------------
# 1. Build a realistic, deliberately MESSY dataset.
# --------------------------------------------------------------------------
TEMPLATES = {
    "billing": [
        "I was charged twice for {x}", "why is my invoice so high this month",
        "can I get a refund for {x}", "my card got billed but I cancelled",
        "there is a strange fee on my statement", "the payment did not go through for {x}",
        "you overcharged me again", "I want my money back for {x}",
    ],
    "technical": [
        "the app keeps crashing when I open {x}", "I get an error loading {x}",
        "the website wont load at all", "login is broken on my phone",
        "everything freezes after the update", "the {x} button does nothing",
        "it says server error every time", "the page is completely blank",
    ],
    "shipping": [
        "where is my package it is late", "my order has not arrived yet",
        "the tracking number does not update", "I got the wrong item in my box",
        "delivery was supposed to be yesterday", "the parcel is stuck in transit",
        "can you ship {x} faster", "my shipment shows delivered but its not here",
    ],
    "cancellation": [
        "I want to cancel my subscription", "please close my account",
        "how do I unsubscribe from {x}", "stop charging me I am leaving",
        "cancel my plan effective today", "I no longer want the service",
        "delete my account permanently", "end my membership please",
    ],
    "praise": [
        "thank you so much this is great", "I love the new {x} feature",
        "your support team is amazing", "best service I have used in years",
        "this app made my day so much easier", "absolutely fantastic experience",
        "you guys are wonderful keep it up", "really happy with {x}",
    ],
}
FILLERS = ["my order", "the premium plan", "this", "your product", "the dashboard",
           "checkout", "the mobile app", "delivery"]
# Short, genuinely VAGUE messages that are hard for anyone to label.
VAGUE = ["help", "this is not working", "?", "please fix", "not happy",
         "what is going on", "see above", "same issue", "still waiting", "ok"]


def messy(text: str) -> str:
    """Inject the kind of noise real user text has: case, typos, padding."""
    if rng.random() < 0.4:
        text = text.lower()
    if rng.random() < 0.25:  # drop a vowel somewhere (typo)
        i = next((k for k, c in enumerate(text) if c in "aeiou"), -1)
        if i > 0:
            text = text[:i] + text[i + 1:]
    if rng.random() < 0.2:
        text = text + rng.choice([" thanks", " asap", " !!", " ..."])
    return text


def build_dataset(n_per_intent=170, noise_rate=0.45):
    """Messages, their true intents, the noisy observed labels, and which rows
    were picked for corruption.

    Each picked row gets a label drawn from all five intents, its own included,
    so about one in five picked rows keeps its true label: the rows picked are
    not the rows that end up wrong. Measure noise with label_report(), which
    compares the labels themselves.

    The generator restarts from SEED on every call, so every call - and every
    script - gets the same dataset.
    """
    global rng
    rng = np.random.default_rng(SEED)
    texts, true_y = [], []
    for ci, intent in enumerate(INTENTS):
        for _ in range(n_per_intent):
            tmpl = rng.choice(TEMPLATES[intent])
            texts.append(messy(tmpl.replace("{x}", rng.choice(FILLERS))))
            true_y.append(ci)
    # sprinkle in genuinely vague messages (assign a random true intent)
    for v in VAGUE * 8:
        texts.append(messy(v))
        true_y.append(int(rng.integers(len(INTENTS))))

    true_y = np.array(true_y)

    # The OBSERVED labels are what a sloppy human gave us: flip `noise_rate`.
    obs_y = true_y.copy()
    flip = rng.random(len(obs_y)) < noise_rate
    obs_y[flip] = rng.integers(0, len(INTENTS), size=flip.sum())
    return np.array(texts), true_y, obs_y, flip


# --------------------------------------------------------------------------
# 2. THE CORE IDEA: recover truth by similarity-weighted neighbour voting.
# --------------------------------------------------------------------------
def semantic_consensus(embeds, observed_labels, k=15):
    """For each row, let its k nearest neighbours vote (weighted by similarity).

    Returns corrected labels, a 0..1 confidence, and the full vote matrix.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(embeds)
    dist, idx = nn.kneighbors(embeds)
    dist, idx = dist[:, 1:], idx[:, 1:]          # drop self
    sim = 1.0 - dist                              # cosine similarity as weight

    n, c = len(embeds), len(INTENTS)
    votes = np.zeros((n, c))
    for i in range(n):
        for j, w in zip(idx[i], sim[i], strict=True):
            votes[i, observed_labels[j]] += max(w, 0.0)
    votes /= votes.sum(axis=1, keepdims=True) + 1e-9
    corrected = votes.argmax(axis=1)
    confidence = votes.max(axis=1)
    return corrected, confidence, votes


def label_report(true_y, obs_y, corrected) -> dict:
    """How noisy the labels were, and what the consensus did to them.

    Everything is counted on the labels that are actually wrong. Counting the
    rows picked for corruption instead would include rows that were picked but
    kept their true label, and credit the consensus with "recovering" labels
    that were never wrong. The cost side is reported too: correct labels the
    consensus changed to wrong ones.
    """
    wrong = obs_y != true_y
    fixed = corrected[wrong] == true_y[wrong]
    broken = corrected[~wrong] != true_y[~wrong]
    return {
        "wrong": wrong,
        "corrupted": float(wrong.mean()),
        "n_corrupted": int(wrong.sum()),
        "recovered": float(fixed.mean()),
        "n_recovered": int(fixed.sum()),
        "broken": float(broken.mean()),
        "n_broken": int(broken.sum()),
        "n_clean": int((~wrong).sum()),
        "accuracy_before": float((obs_y == true_y).mean()),
        "accuracy_after": float((corrected == true_y).mean()),
    }


# --------------------------------------------------------------------------
# 3. Train + evaluate. Does denoising actually buy us accuracy?
# --------------------------------------------------------------------------
def train_eval(X_tr, y_tr, X_te, y_te, sample_weight=None):
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X_tr, y_tr, sample_weight=sample_weight)
    pred = clf.predict(X_te)
    return accuracy_score(y_te, pred), pred


# --------------------------------------------------------------------------
# 4. Beautiful visuals.
# --------------------------------------------------------------------------
def _style(ax, title):
    ax.set_title(title, color=FG, fontsize=12, fontweight="bold", loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)


def scatter(ax, xy, labels, title, alpha=0.85, sizes=18):
    for ci, intent in enumerate(INTENTS):
        m = labels == ci
        ax.scatter(xy[m, 0], xy[m, 1], s=sizes, c=PALETTE[ci], alpha=alpha,
                   edgecolors="none", label=intent)
    _style(ax, title)


def viz_problem(xy, true_y, obs_y, wrong):
    fig = plt.figure(figsize=(14, 6.2), facecolor=BG)
    gs = GridSpec(1, 2, figure=fig, wspace=0.08)
    ax1 = fig.add_subplot(gs[0], facecolor=BG)
    scatter(ax1, xy, true_y, "Hidden TRUTH  (what each message really is)")
    ax2 = fig.add_subplot(gs[1], facecolor=BG)
    scatter(ax2, xy, obs_y, f"OBSERVED labels  ({wrong.mean():.0%} are wrong)", alpha=0.85)
    # mark the mislabelled points
    ax2.scatter(xy[wrong, 0], xy[wrong, 1], s=70, facecolors="none",
                edgecolors="white", linewidths=0.7, alpha=0.5, label="mislabelled")
    leg = ax2.legend(loc="upper right", fontsize=8, framealpha=0.2)
    for t in leg.get_texts():
        t.set_color(FG)
    fig.suptitle("STEP 1  —  A vague dataset: meaning is clean, labels are not",
                 color=PALETTE[0], fontsize=16, fontweight="bold", x=0.012, ha="left")
    fig.savefig(f"{OUT}/1_problem.png", dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def viz_denoising(xy, corrected, confidence, recovered):
    fig = plt.figure(figsize=(14, 6.2), facecolor=BG)
    gs = GridSpec(1, 2, width_ratios=[1.4, 1], figure=fig, wspace=0.15)
    ax1 = fig.add_subplot(gs[0], facecolor=BG)
    # colour by corrected label, brightness by confidence
    for ci in range(len(INTENTS)):
        m = corrected == ci
        ax1.scatter(xy[m, 0], xy[m, 1], s=12 + 60 * confidence[m],
                    c=PALETTE[ci], alpha=0.35 + 0.6 * confidence[m], edgecolors="none")
    _style(ax1, "Consensus-CORRECTED labels  (size/brightness = confidence)")

    ax2 = fig.add_subplot(gs[1], facecolor=BG)
    ax2.hist(confidence, bins=25, color=PALETTE[1], alpha=0.9)
    ax2.axvline(0.6, color=PALETTE[2], ls="--", lw=2)
    ax2.text(0.61, ax2.get_ylim()[1] * 0.9, "confidence gate", color=PALETTE[2],
             fontsize=9)
    ax2.set_title("How sure is the consensus?", color=FG, fontsize=12,
                  fontweight="bold", loc="left")
    ax2.set_xlabel("confidence", color=FG)
    ax2.tick_params(colors=FG)
    for s in ax2.spines.values():
        s.set_color(GRID)
    fig.suptitle(f"STEP 2  —  Neighbour voting recovered "
                 f"{recovered:.0%} of the corrupted labels",
                 color=PALETTE[0], fontsize=16, fontweight="bold", x=0.012, ha="left")
    fig.savefig(f"{OUT}/2_denoising.png", dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def viz_results(accs, cms):
    fig = plt.figure(figsize=(14, 6.2), facecolor=BG)
    gs = GridSpec(1, 3, width_ratios=[1.1, 1, 1], figure=fig, wspace=0.25)

    ax = fig.add_subplot(gs[0], facecolor=BG)
    names = list(accs.keys())
    vals = [accs[n] for n in names]
    bars = ax.bar(names, vals, color=[GRID, PALETTE[3], PALETTE[0]])
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}",
                ha="center", color=FG, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("Test accuracy on CLEAN data", color=FG, fontsize=12,
                 fontweight="bold", loc="left")
    ax.tick_params(colors=FG, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)

    for k, (label, cm) in enumerate(cms.items()):
        axc = fig.add_subplot(gs[k + 1], facecolor=BG)
        axc.imshow(cm, cmap="magma")
        axc.set_title(label, color=FG, fontsize=11, fontweight="bold", loc="left")
        axc.set_xticks(range(len(INTENTS)))
        axc.set_yticks(range(len(INTENTS)))
        axc.set_xticklabels(INTENTS, rotation=45, ha="right", color=FG, fontsize=7)
        axc.set_yticklabels(INTENTS, color=FG, fontsize=7)
        for s in axc.spines.values():
            s.set_color(GRID)
    fig.suptitle("STEP 3  —  Training on corrected data gives more accurate answers",
                 color=PALETTE[0], fontsize=16, fontweight="bold", x=0.012, ha="left")
    fig.savefig(f"{OUT}/3_results.png", dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
def run(embeddings: np.ndarray | None = None) -> dict:
    """Build the data, clean the labels, train the three models. No output."""
    texts, true_y, obs_y, _picked = build_dataset()
    embeds = embed(texts) if embeddings is None else embeddings

    # Original experiment: hold out true labels for scoring, but clean the whole pool.
    idx = np.arange(len(texts))
    tr, te = train_test_split(idx, test_size=0.25, random_state=0, stratify=true_y)

    corrected, confidence, _ = semantic_consensus(embeds, obs_y, k=15)
    report = label_report(true_y, obs_y, corrected)

    acc_noisy, pred_noisy = train_eval(embeds[tr], obs_y[tr], embeds[te], true_y[te])
    acc_corr, _ = train_eval(embeds[tr], corrected[tr], embeds[te], true_y[te])
    gate = confidence[tr] >= 0.6
    acc_gate, pred_gate = train_eval(embeds[tr][gate], corrected[tr][gate],
                                     embeds[te], true_y[te])
    return {
        "texts": texts, "true_y": true_y, "obs_y": obs_y, "embeds": embeds,
        "corrected": corrected, "confidence": confidence, "report": report,
        "te": te, "pred_noisy": pred_noisy, "pred_gate": pred_gate,
        "kept_by_gate": float(gate.mean()),
        "accuracy": {"raw": acc_noisy, "corrected": acc_corr, "gated": acc_gate},
    }


def run_grouped(embeddings: np.ndarray | None = None) -> dict:
    """Train with cleaned labels and test on unseen exact message strings."""
    texts, true_y, obs_y, _ = build_dataset()
    embeds = embed(texts) if embeddings is None else embeddings
    # Keep identical strings together even when their true labels differ.
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
    tr, te = next(folds.split(embeds, true_y, groups=texts))
    X_tr, X_te = embeds[tr], embeds[te]
    corrected, confidence, _ = semantic_consensus(X_tr, obs_y[tr], k=15)
    gate = confidence >= 0.6

    acc_raw, _ = train_eval(X_tr, obs_y[tr], X_te, true_y[te])
    acc_corrected, _ = train_eval(X_tr, corrected, X_te, true_y[te])
    acc_gated, _ = train_eval(X_tr[gate], corrected[gate], X_te, true_y[te])
    return {
        "tr": tr, "te": te, "kept_by_gate": float(gate.mean()),
        "accuracy": {"raw": acc_raw, "corrected": acc_corrected, "gated": acc_gated},
    }


STABILITY_TRIALS = 30


def stability(trials: int = STABILITY_TRIALS, scale: float = 1e-6) -> dict:
    """Rerun everything with the embeddings nudged by `scale`, `trials` times.

    The dataset repeats many messages word for word, so many neighbours are
    exactly tied, and rounding decides which of them get picked. A nudge far
    too small to change any meaning re-rolls those ties. The spread across
    runs separates the results that are real from tie-breaking luck - and two
    embedding libraries that agree to six decimal places can land on
    different sides of it.
    """
    texts, *_ = build_dataset()
    base = embed(texts)
    keys = ["recovered", "broken", "accuracy_after"]
    out: dict[str, list[float]] = {k: [] for k in keys + ["raw", "corrected", "gated"]}
    for t in range(trials):
        nudge = np.random.default_rng(1000 + t).normal(scale=scale, size=base.shape)
        e = (base + nudge).astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        r = run(embeddings=e)
        for k in keys:
            out[k].append(r["report"][k])
        for k in ("raw", "corrected", "gated"):
            out[k].append(r["accuracy"][k])
    arrays = {k: np.array(v) for k, v in out.items()}
    arrays["corrected_beats_raw"] = int((arrays["corrected"] > arrays["raw"]).sum())
    arrays["gated_beats_corrected"] = int((arrays["gated"] > arrays["corrected"]).sum())
    arrays["trials"] = trials
    return arrays


def print_stability(s: dict) -> None:
    print(f"\nAcross {s['trials']} runs with the embeddings nudged by 1e-6 "
          f"(median, then range):")
    rows = [("wrong labels put right", "recovered"), ("right labels made wrong", "broken"),
            ("label accuracy after", "accuracy_after"), ("model on RAW labels", "raw"),
            ("model on CORRECTED labels", "corrected"), ("corrected + gate", "gated")]
    for label, key in rows:
        v = s[key] * 100
        print(f"  {label:<26} {np.median(v):5.1f}%   {v.min():5.1f} - {v.max():5.1f}%")
    print(f"  corrected beats raw in {s['corrected_beats_raw']} of {s['trials']} runs; "
          f"the gate beats plain correction in {s['gated_beats_corrected']} of {s['trials']}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate synthetic label cleaning.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stability", action="store_true", help="reproduce the original tables")
    mode.add_argument("--grouped-holdout", action="store_true",
                      help="hold out exact message groups and clean only training labels")
    args = parser.parse_args()
    if args.grouped_holdout:
        result = run_grouped()
        print(f"Grouped holdout: {len(result['tr'])} train rows, {len(result['te'])} test rows")
        for name, value in result["accuracy"].items():
            print(f"  {name:>9} labels: {value:.1%}")
        print(f"  Confidence gate kept {result['kept_by_gate']:.0%} of training rows.")
        return

    if args.stability:
        print(f"Rerunning everything {STABILITY_TRIALS} times...")
        print_stability(stability())
        return

    print("Building a messy customer-message dataset, embedding it, and cleaning "
          "the labels...")
    r = run()
    rep, acc = r["report"], r["accuracy"]
    print(f"  {len(r['texts'])} messages | {rep['corrupted']:.1%} of labels are wrong "
          f"({rep['n_corrupted']} rows)")

    print("\n================  RESULTS  ================")
    print(f"  wrong labels put right      : {rep['recovered']:.1%} "
          f"({rep['n_recovered']} of {rep['n_corrupted']})")
    print(f"  right labels made wrong     : {rep['broken']:.1%} "
          f"({rep['n_broken']} of {rep['n_clean']})")
    print(f"  label accuracy              : {rep['accuracy_before']:.1%} -> "
          f"{rep['accuracy_after']:.1%}")
    print(f"  model on RAW noisy labels   : {acc['raw']:.1%}")
    print(f"  model on CORRECTED labels   : {acc['corrected']:.1%}")
    print(f"  corrected + confidence gate : {acc['gated']:.1%}  "
          f"(trained on the {r['kept_by_gate']:.0%} of rows the gate kept)")
    print("==========================================")
    print("One run. Ties between repeated messages make these move by a point or")
    print("more; run with --stability to see how much.\n")

    print("Rendering visuals...")
    OUT.mkdir(parents=True, exist_ok=True)
    xy = PCA(n_components=2, random_state=0).fit_transform(r["embeds"])
    viz_problem(xy, r["true_y"], r["obs_y"], rep["wrong"])
    viz_denoising(xy, r["corrected"], r["confidence"], rep["recovered"])
    true_te = r["true_y"][r["te"]]
    cms = {
        "Before (noisy)": confusion_matrix(true_te, r["pred_noisy"]),
        "After (gated)":  confusion_matrix(true_te, r["pred_gate"]),
    }
    accs = {
        "raw noisy\nlabels": acc["raw"],
        "consensus\ncorrected": acc["corrected"],
        "corrected +\nconfidence gate": acc["gated"],
    }
    viz_results(accs, cms)
    print(f"Saved 3 figures to '{OUT}/'. Done.")


if __name__ == "__main__":
    main()
