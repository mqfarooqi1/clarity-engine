# BANKING77 label-audit pilot

With the default text audit, 120 of 161 suggested labels matched the published label (74.5% precision). The audit restored 120 of 308 deliberately changed labels (39.0% recovery). In the unmodified control, it flagged 64 of 3,080 rows (2.1%) for neighbor disagreement.

## Setup

The pilot used the public BANKING77 test split released by PolyAI, with 3,080 rows and 77 intents of 40 rows each. It contained 3,079 distinct texts after the auditor trimmed whitespace. The original CSV's `category` column became `label` for the CLI. Its text and row order were preserved. Attribution goes to Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson, and Ivan Vulić (2020). [Source CSV](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/banking_data/test.csv), [dataset card](https://huggingface.co/datasets/PolyAI/banking77), [paper](https://aclanthology.org/2020.nlp4convai-1.5/), [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

Both runs used [`label_audit.py`](../label_audit.py) with its defaults: character 1–4-gram TF-IDF, 15 nearest neighbors, minimum cosine similarity of 0.35, and minimum similarity-weighted vote share of 0.60. A suggestion also requires at least two distinct supporting texts. The published labels served as the scoring reference.

The control used the published labels. For the trial, a single Python `random.Random(77)` visited the case-sensitive labels in sorted order. For each class, it sampled four of the 40 rows without replacement from the rows in source order. In sampled order, it replaced each label with a uniform draw from the sorted list of the other 76 labels, allowing repeated destinations. That changed 308 rows (10.0%), with 36–46 rows per label after corruption. The settings and seed were fixed before scoring.

## Results

| Row-level measure | Unmodified control | Corruption trial |
| --- | ---: | ---: |
| Labels changed for the experiment | 0 | 308 |
| Rows flagged for review | 64 (2.1%) | 161 (5.2%) |
| Rows with a suggested label | 64 | 161 |
| Rows flagged for conflicting labels on identical text | 0 | 0 |
| Injected changes flagged | — | 123 / 308 (39.9%) |
| Unchanged rows flagged | 64 / 3,080 (2.1%) | 38 / 2,772 (1.4%) |
| Suggested-label precision against the reference | — | 120 / 161 (74.5%) |
| Injected changes restored | — | 120 / 308 (39.0%) |

Of the 123 injected changes that were flagged, 120 received the published label and three received another label. The other 185 injected changes were missed. Applying every trial suggestion would have raised exact agreement with the published labels from 2,772/3,080 (90.0%) to 2,854/3,080 (92.7%), including 38 new disagreements. The control measures how often the auditor disagrees with the existing label assignments. Confirming an original labeling error would require independent review.

## First 20 trial rows in report order

Sixteen suggestions restored the published label, one proposed another label on a deliberately changed row, and three proposed a change on an untouched row. Record numbers are one-based CSV data records, excluding the header. Evidence shows records for the supporting neighbor texts, up to three per suggestion. The vote share measures weighted support among eligible neighbors, and suggestions tied by vote share are ordered by text.

| Rank | Record | Supplied label | Published label | Suggested label | Vote share | Example neighbor records | Result |
| ---: | ---: | --- | --- | --- | ---: | --- | --- |
| 1 | 438 | `change_pin` | `exchange_via_app` | `fiat_currency_support` | 1.000 | 256, 253 | Wrong suggestion |
| 2 | 1282 | `fiat_currency_support` | `visa_or_mastercard` | `visa_or_mastercard` | 1.000 | 1283, 1304, 1295 | Restored |
| 3 | 732 | `pending_transfer` | `top_up_limits` | `top_up_limits` | 1.000 | 749, 739, 736 | Restored |
| 4 | 541 | `pending_card_payment` | `pin_blocked` | `pin_blocked` | 1.000 | 557, 536, 525 | Restored |
| 5 | 2996 | `declined_cash_withdrawal` | `apple_pay_or_google_pay` | `apple_pay_or_google_pay` | 1.000 | 2971, 2986, 2982 | Restored |
| 6 | 782 | `pending_top_up` | `wrong_amount_of_cash_received` | `wrong_amount_of_cash_received` | 1.000 | 787, 780, 777 | Restored |
| 7 | 854 | `supported_cards_and_currencies` | `transfer_not_received_by_recipient` | `transfer_not_received_by_recipient` | 1.000 | 847, 844, 880 | Restored |
| 8 | 2856 | `Refund_not_showing_up` | `activate_my_card` | `activate_my_card` | 1.000 | 2863, 2865, 2869 | Restored |
| 9 | 2027 | `exchange_charge` | `verify_source_of_funds` | `verify_source_of_funds` | 1.000 | 2006, 2040, 2024 | Restored |
| 10 | 1423 | `compromised_card` | `compromised_card` | `card_payment_not_recognised` | 1.000 | 1111, 1104 | Unchanged label |
| 11 | 2675 | `top_up_failed` | `top_up_failed` | `apple_pay_or_google_pay` | 1.000 | 2973, 2979 | Unchanged label |
| 12 | 198 | `unable_to_verify_identity` | `extra_charge_on_statement` | `extra_charge_on_statement` | 1.000 | 189, 196, 182 | Restored |
| 13 | 644 | `pending_top_up` | `pending_top_up` | `direct_debit_payment_not_recognised` | 1.000 | 1489, 1488 | Unchanged label |
| 14 | 334 | `why_verify_identity` | `automatic_top_up` | `automatic_top_up` | 1.000 | 343, 333, 355 | Restored |
| 15 | 512 | `pin_blocked` | `age_limit` | `age_limit` | 0.947 | 498, 516, 508 | Restored |
| 16 | 1904 | `top_up_limits` | `terminate_account` | `terminate_account` | 0.942 | 1918, 1908, 1892 | Restored |
| 17 | 1745 | `topping_up_by_card` | `declined_transfer` | `declined_transfer` | 0.939 | 1746, 1734, 1728 | Restored |
| 18 | 1501 | `contactless_not_working` | `direct_debit_payment_not_recognised` | `direct_debit_payment_not_recognised` | 0.938 | 1482, 1508, 1481 | Restored |
| 19 | 327 | `card_delivery_estimate` | `automatic_top_up` | `automatic_top_up` | 0.938 | 353, 326, 347 | Restored |
| 20 | 2429 | `transfer_fee_charged` | `getting_spare_card` | `getting_spare_card` | 0.935 | 2417, 2423, 2434 | Restored |

The source texts help explain the highest-ranked disagreements. Record 438 asks about exchanging currencies through the app, while the two supporting rows ask about exchanging into euros without mentioning the app. Record 1423 reports a compromised card, while the supporting rows also describe unrecognized payments. In records 2675 and 644, an unspecified top-up failure and a top-up delay drew suggestions about mobile wallets and unauthorized direct debits, respectively. Among the recoveries, records 782 and 327 have close paraphrases, and the neighbors for record 334 clarify an apparent typo in the top-up question.

## Limits

This is a single seed on one balanced, public English banking dataset. Random replacements across intents often make the supplied label obviously unrelated. Annotation errors between closely related intents could be harder to detect. Every row is audited using neighbors from the same split and their supplied labels, including injected changes, so the result describes an audit of a batch. The pilot measures agreement with the published labels and has no independently adjudicated error set or estimate of precision on naturally occurring errors. Several disagreements had unanimous eligible neighbor support, consistent with vote share being an uncalibrated ranking score.

## Reproduce

The run used Windows, Python 3.14.10, scikit-learn 1.9.0, NumPy 2.4.6, and SciPy 1.17.1. Install the matching dependencies in a Python environment with `python -m pip install "scikit-learn==1.9.0" "numpy==2.4.6" "scipy==1.17.1"`.

Save the Python block below as `banking77_pilot.py` outside the repository. From the repository root, run `python -B <path-to-banking77_pilot.py>`. To use a locally downloaded [source CSV](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv), pass its path as the first argument. The script checks the CSV checksum, runs the audit twice with temporary inputs and reports, and prints results and row IDs.

```python
import csv
import hashlib
import importlib.metadata
import io
import json
import platform
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

SOURCE = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)
SHA256 = "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"
SEED = 77
CHANGES_PER_CLASS = 4


def run_audit(directory, name, rows, labels):
    input_path = directory / f"{name}.csv"
    output_path = directory / f"{name}.json"
    with input_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("text", "label"))
        writer.writerows((row["text"], label) for row, label in zip(rows, labels, strict=True))
    subprocess.run(
        [sys.executable, "-B", "label_audit.py", str(input_path), "--output", str(output_path)],
        check=True,
    )
    return json.loads(output_path.read_text(encoding="utf-8"))


def score(report, reference, edited):
    queue = []
    for finding in report["findings"]:
        for observation in finding["observations"]:
            record = observation["record"]
            queue.append(
                {
                    "record": record,
                    "supplied": observation["label"],
                    "native": reference[record - 1],
                    "suggested": finding["suggested_label"],
                    "vote_share": finding["neighbor_vote_share"],
                    "edited": record - 1 in edited,
                    "evidence_records": [
                        item["records"][0] for item in finding["evidence"]
                    ],
                }
            )
    suggestions = [row for row in queue if row["suggested"] is not None]
    restored = [row for row in suggestions if row["suggested"] == row["native"]]
    flagged_edited = sum(row["edited"] for row in queue)
    suggested_edited = sum(row["edited"] for row in suggestions)
    assert len(queue) == report["records_for_review"]
    assert len({row["record"] for row in queue}) == len(queue)
    assert all(row["edited"] for row in restored)
    return {
        "distinct_texts": report["distinct_texts"],
        "findings": len(report["findings"]),
        "conflict_findings": sum(f["reason"] == "conflicting_labels" for f in report["findings"]),
        "flagged": len(queue),
        "conflict_rows": len(queue) - len(suggestions),
        "suggested": len(suggestions),
        "flagged_edited": flagged_edited,
        "suggested_edited": suggested_edited,
        "restored": len(restored),
        "flagged_unchanged": len(queue) - flagged_edited,
        "suggested_unchanged": len(suggestions) - suggested_edited,
        "hypothetical_matching_after_all_suggestions": (
            len(reference) - len(edited) + len(restored) - (len(suggestions) - suggested_edited)
        ),
        "top_20": queue[:20],
    }


if len(sys.argv) > 1:
    raw = Path(sys.argv[1]).read_bytes()
else:
    with urlopen(SOURCE, timeout=30) as response:
        raw = response.read()
assert hashlib.sha256(raw).hexdigest() == SHA256

with io.StringIO(raw.decode("utf-8-sig"), newline="") as stream:
    rows = list(csv.DictReader(stream, strict=True))
reference = [row["category"] for row in rows]
native_counts = Counter(reference)
classes = sorted(native_counts)
assert len(reference) == 3080 and len(classes) == 77 and set(native_counts.values()) == {40}

rng = random.Random(SEED)
trial = reference.copy()
edited = set()
for label in classes:
    indices = [index for index, native in enumerate(reference) if native == label]
    alternatives = [other for other in classes if other != label]
    for index in rng.sample(indices, CHANGES_PER_CLASS):
        trial[index] = rng.choice(alternatives)
        edited.add(index)
assert len(edited) == 308 and sum(a != b for a, b in zip(trial, reference, strict=True)) == len(edited)

with tempfile.TemporaryDirectory(prefix="banking77-pilot-") as temp:
    directory = Path(temp)
    control = run_audit(directory, "native", rows, reference)
    changed = run_audit(directory, "corrupted", rows, trial)
    results = {
        "python": platform.python_version(),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "numpy": importlib.metadata.version("numpy"),
        "scipy": importlib.metadata.version("scipy"),
        "classes": len(classes),
        "rows": len(rows),
        "native_class_size_range": [min(native_counts.values()), max(native_counts.values())],
        "trial_class_size_range": [min(Counter(trial).values()), max(Counter(trial).values())],
        "edited_rows": len(edited),
        "audit_parameters": {
            key: changed[key] for key in ("embedding", "neighbors", "min_similarity", "min_vote_share")
        },
        "control": score(control, reference, set()),
        "trial": score(changed, reference, edited),
    }
    print(json.dumps(results, indent=2))
```
