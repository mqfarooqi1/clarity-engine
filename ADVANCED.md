# Notes: cleaning noisy labels and what to train on

These are my longer notes behind the scripts in this repo — the stuff that
didn't fit in the README. It's a survey of the approaches I considered for
"the labels are wrong, what now," roughly in the order I'd actually reach for
them, plus where an LLM fits. Nothing here is novel; it's me writing down the
standard playbook so I remember it, with pointers to the small demos that make
each piece concrete.

Standard caveat: everything in this repo runs on synthetic data with uniform
random label noise, which is the friendly case. Real noise is correlated with
class and with hard examples, so treat the numbers as illustrative.

---

## Start by treating it as a data problem

When accuracy is low on noisy labels, the reflex is to reach for a bigger model.
Usually that's the wrong lever — a bigger model just fits the wrong labels more
faithfully. Fixing the labels first tends to pay off more for less effort. The
rest of these notes are about doing that without spending a fortune.

The cheap framing that organises everything below: **route work by difficulty.**
Don't send every row to an expensive LLM. Use cheap methods first and escalate
only what they can't resolve.

```
   raw noisy corpus
        │
        ▼  cheap: embed + neighbour voting        -> fixes the dense, easy cases
        ▼  cheap: confident learning              -> flags likely errors statistically
        ▼  expensive: LLM on the hard residual    -> reasons through real ambiguity
        ▼  train the final model on what's left
        ▼  calibrate + allow "unsure"             -> trustworthy, with a human fallback
```

---

## 1. Embedding + neighbour voting (the cheap workhorse)

Covered in the README and implemented in `clarity_engine.py`. Embed everything,
find each row's nearest neighbours, let them vote on the label weighted by
similarity. Random noise averages out; the true class stays the plurality.

- Cheap, and it handles the dense, unambiguous majority.
- It fails exactly where the data is genuinely vague — sparse regions, very short
  messages, boundary cases. Those show up as low-confidence rows, which is the
  natural hand-off point to the LLM step.

This is essentially label propagation / a soft k-NN smoother. I like it because
it's easy to inspect, not because it's clever.

---

## 2. Confident learning (a second opinion)

[Confident Learning](https://arxiv.org/abs/1911.00068) (the method in `cleanlab`)
estimates the joint distribution of noisy-vs-true labels from a model's
out-of-fold predicted probabilities, then ranks which specific rows are most
likely mislabelled. It's a useful cross-check on the neighbour method: one uses
geometry, the other uses a model's probabilities. Where they agree, I'd trust the
correction; where they disagree, that's a candidate for human review or the LLM.

I didn't wire this in (it's a one-liner with `cleanlab` if you want it), but it's
the obvious next thing to add.

---

## 3. Using an LLM for the part that's actually hard

The cheap tiers leave a residual of genuinely ambiguous rows. That's where an LLM
earns its cost — not relabelling the whole dataset, which is slow and expensive,
but adjudicating the cases the cheap methods couldn't. Implemented in
`llm_denoise.py`.

A few things that make this usable rather than a science project:

- **Give it the taxonomy with definitions and the row's neighbours as context.**
  The neighbours ground the model in your actual data instead of its priors.
- **Structured outputs.** Constrain the response to a schema with the label as an
  enum (plus an `"uncertain"` option). You get a valid label every time, no regex
  parsing.
- **Let it abstain.** Force a confidence and allow "uncertain." Anything below a
  threshold goes to a human rather than being silently guessed.
- **Self-consistency for the worst cases.** Sample a few times and take the
  majority; the spread is a rough uncertainty signal.
- **Spend the budget where it moves the needle.** Rank the unresolved pool by
  uncertainty and send the LLM the top of the list. A few thousand good
  adjudications usually recover most of what a full relabel would, far cheaper.

`llm_denoise.py` uses Claude with adaptive thinking, schema-constrained output,
neighbour context, and an abstain path. It does not use prompt caching: its
instructions are a few hundred tokens, below the minimum length the API will
cache, so a cache breakpoint would do nothing.

---

## 4. What to actually train

Once the labels are reasonable:

### 4.1 Start simple: frozen encoder + light head

A pretrained sentence-transformer (frozen) plus a logistic-regression or small-MLP
head. This is what the README trains and it already gets ~90%. The representation
does the work; the head is cheap and retrains in seconds. Do this first.

### 4.2 If you need small-and-fast in production: distillation

You can't serve a frontier LLM on every request, but you can use it once, offline,
as a teacher to label a large pool with soft probabilities, then train a small
student to imitate those. The student ends up cheap to serve and close to the
teacher in accuracy.

The often-quoted advantage of *soft* labels over hard ones (the probability
distribution carries inter-class information a hard label throws away) did not
show up here at all — see the demo note below.

> `distill_demo.py` runs this: a 384-d teacher labels the pool with
> temperature-softened probabilities, and a tiny 8-d student (45 params) imitates
> it, keeping about 97% of the teacher's accuracy. That part holds. The soft-label
> advantage does not: an earlier version appeared to show one, but it was 0.4
> points on a single split — one test message — with the two students starting
> from different random weights. Compared fairly, each pair from the same start,
> over 30 splits, soft labels came out 0.5 points *worse* on average (95% CI −0.84
> to −0.14) and won only 8 of the 30. Worth testing on your own data rather than
> assuming.

### 4.3 If a frozen head plateaus: fine-tune small (LoRA/QLoRA)

Parameter-efficient fine-tuning of a small transformer on the cleaned labels.
Cheap (you train a few adapter layers, not the whole model), and worth it only
after 4.1 and 4.2 stop improving. Smallest lever, most effort.

### 4.4 If you have no labels at all: weak supervision

[Snorkel](https://www.snorkel.org/)-style: write noisy labelling functions (rules,
regexes, and now LLM prompts) and let a label model reconcile them into
probabilistic labels. LLMs make good labelling functions — cheap to write, broad
coverage.

---

## 5. Making the model trustworthy, not just accurate

A model that's 70% accurate but reports 99% confidence everywhere is worse than
useless downstream.

### 5.1 Calibration

Fit a single temperature parameter on a held-out set so predicted probabilities
match observed accuracy, and measure it with Expected Calibration Error (ECE).
Cheap, and it's the difference between confidence scores that mean something and
ones that don't. I didn't implement it here; I should have.

### 5.2 Conformal prediction

[Conformal prediction](https://arxiv.org/abs/2107.07511) gives a distribution-free
coverage guarantee: instead of one label it returns a set that contains the true
label with, say, 90% probability. Easy rows get a one-element set; vague ones get
two or three. It wraps any model.

> `conformal_demo.py` implements split conformal with randomised APS, and set
> size adapts — confident messages get a single label, a vague "ok" expands to
> several. Plain (non-randomised) APS over-covered and produced bloated sets on
> this data, which is why I used the randomised variant. But the randomised
> variant can only hit its target by sometimes returning an *empty* set, and a
> practical version that never does — always keeping the top class — can never
> cover less than the classifier's own top-1 accuracy (95% here). So at 80% and
> 90% targets it covers about 98%. The guarantee holds; it just stops tracking the
> target. The demo prints both versions, averaged over 200 random draws: the
> textbook rule lands at 81.2%, 90.3% and 95.9% for targets of 80, 90 and 95%,
> returning an empty set up to 17% of the time.

### 5.3 Abstention + human-in-the-loop

Let the model route to a human. Combine a low confidence, a large conformal set,
or low neighbour consensus into an abstain signal. The abstained rows are exactly
your next batch to label by hand — which feeds back into step 3.

---

## 6. Scaling to real datasets

The scripts run on a toy set in seconds. The same code runs on millions of rows
with a few changes:

- **Nearest neighbours:** swap exact k-NN for an ANN index (FAISS / ScaNN /
  hnswlib) past ~100k rows.
- **Embedding:** batch on a GPU and cache the vectors; you only embed once.
- **LLM step:** use the Batches API (about half price, async), and prompt-cache the
  shared taxonomy/instructions once they're long enough to cache — that prefix is
  identical on every call, but the API ignores breakpoints below a minimum length,
  which this repo's short prompt doesn't reach.
- **Storage:** a vector DB; shard and stream.

---

## 7. How I'd measure whether any of this helped

- **Clean held-out accuracy** on a small, carefully-labelled gold set the cleaning
  pipeline never touches. This is the number that matters; everything else is a
  proxy.
- **Label-recovery rate** on synthetically corrupted data (what the README
  reports) — counted on the labels that are actually wrong, and reported
  alongside the correct labels the cleaning breaks.
- **Calibration (ECE)** — are the confidences honest?
- **Coverage and set size** if you use conformal.
- **Cost per corrected label** — the metric that decides whether the LLM tier is
  worth turning on.

---

## 8. Things that bit me / things to watch

- Relabelling everything with the LLM is wasteful. Triage first.
- Don't trust LLM labels blind — require structured output, a confidence, and an
  abstain option, and spot-check against gold.
- Keep the gold test set away from the cleaner, or you'll fool yourself.
- The soft-label distillation benefit is data- and capacity-dependent; don't
  assume it. Here it didn't appear at all.
- Check that a result is stable before reporting it. In this repo, ties between
  repeated messages moved the confidence-gate result by up to eight points from
  rounding alone, and the gate turned out to help half the time or less. Even
  the processor matters: the last bits of the embeddings differ between CPUs,
  and that was enough to change how many rows landed on the gate's cut-off.
- Uncalibrated confidence is the quiet failure mode. Calibrate, and allow "unsure."

---

Muhammad Farooqi · https://github.com/mqfarooqi1 · see `clarity_engine.py`,
`llm_denoise.py`, `distill_demo.py`, and `conformal_demo.py` for the code.
