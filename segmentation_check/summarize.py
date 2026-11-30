import sys
import time
from pathlib import Path

import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is missing. Install it with:  pip install matplotlib")
    sys.exit(1)

from run_segmentation import MODELS, load_model, segment_word

HERE = Path(__file__).parent
RESULTS = HERE / "results"
LABELED_PATH = RESULTS / "review_labeled.csv"
FIGURE_PATH = RESULTS / "model_comparison.png"
REPORT_PATH = RESULTS / "RESULTS.md"

VALID_LABELS = {"Y", "N", "N/A"}
ERROR_TYPES = ("harmful", "harmless")
WARMUP_ROWS = 3
COLORS = {"base": "#257de0", "tiny": "#f47230"}

# Tiny labels for the rows where the models disagree, keyed by Excel row (index + 2).
TINY_OVERRIDES = {
    3: ("Y", ""),
    21: ("N", "harmless - missed prefix (מ + סלסלה)"),
}


def stop(message: str, rows: pd.DataFrame) -> None:
    print(message)
    print(rows.to_string())
    sys.exit(1)


def error_type(note: str) -> str | None:
    return next((t for t in ERROR_TYPES if note.strip().startswith(t)), None)


def load_labels() -> pd.DataFrame:
    df = pd.read_csv(
        LABELED_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
    df["excel_row"] = df.index + 2

    bad_labels = df[~df["correct"].isin(VALID_LABELS)]
    if not bad_labels.empty:
        stop(
            "Unexpected values in `correct`:",
            bad_labels[["excel_row", "word", "correct"]],
        )

    agree = df["agree"].str.strip().str.lower()
    if not agree.isin({"true", "false"}).all():
        stop(
            "Unexpected values in `agree`:",
            df[~agree.isin({"true", "false"})][["excel_row", "word", "agree"]],
        )
    df["agree"] = agree == "true"
    df["is_trap"] = df["is_trap"].str.strip().str.lower() == "true"

    df["base_label"], df["base_note"] = df["correct"], df["note"]
    df["tiny_label"], df["tiny_note"] = df["correct"], df["note"]

    unknown = df[~df["agree"] & ~df["excel_row"].isin(TINY_OVERRIDES)]
    if not unknown.empty:
        stop(
            "Disagreement rows without a given tiny label:",
            unknown[["excel_row", "word", "base_split", "tiny_split"]],
        )
    for excel_row, (label, note) in TINY_OVERRIDES.items():
        idx = excel_row - 2
        df.loc[idx, ["tiny_label", "tiny_note"]] = [label, note]

    for model in MODELS:
        is_error = df[f"{model}_label"] == "N"
        untyped = df[is_error & df[f"{model}_note"].map(error_type).isna()]
        if not untyped.empty:
            stop(
                f"{model}: N rows whose note doesn't start with harmful/harmless:",
                untyped[["excel_row", "word", f"{model}_note"]],
            )

    return df


def accuracy(labels: pd.Series) -> float:
    scored = labels[labels != "N/A"]
    return 100 * (scored == "Y").mean()


def score(df: pd.DataFrame, model: str) -> dict:
    labels, notes = df[f"{model}_label"], df[f"{model}_note"]
    scored = labels != "N/A"
    error_types = notes[labels == "N"].map(error_type)
    return {
        "scored": int(scored.sum()),
        "correct": int((labels == "Y").sum()),
        "accuracy": accuracy(labels),
        "harmful": int((error_types == "harmful").sum()),
        "harmless": int((error_types == "harmless").sum()),
        "trap_accuracy": accuracy(labels[df["is_trap"]]),
        "sample_accuracy": accuracy(labels[~df["is_trap"]]),
        "trap_scored": int((scored & df["is_trap"]).sum()),
        "sample_scored": int((scored & ~df["is_trap"]).sum()),
    }


def time_model(df: pd.DataFrame, model_name: str) -> dict:
    tokenizer, model = load_model(MODELS[model_name])
    rows = list(zip(df["sentence"], df["word"]))

    for sentence, word in rows[:WARMUP_ROWS]:
        segment_word(tokenizer, model, sentence, word)

    start = time.perf_counter()
    for sentence, word in rows:
        segment_word(tokenizer, model, sentence, word)
    elapsed = time.perf_counter() - start

    return {
        "ms_per_sentence": 1000 * elapsed / len(rows),
        "params": sum(p.numel() for p in model.parameters()),
    }


def decision(m: dict) -> str:
    """README decision rule, applied as written."""
    if m["harmful"] > 7 or m["accuracy"] < 80:
        return "Rethink"
    if 3 <= m["harmful"] <= 7:
        return "Fix"
    if m["accuracy"] >= 90 and m["harmful"] <= 2:
        return "Pass"
    return "Not covered by the rule"


def prefer_tiny(base: dict, tiny: dict) -> bool:
    within_3_points = base["accuracy"] - tiny["accuracy"] <= 3
    no_extra_harmful = tiny["harmful"] <= base["harmful"]
    return within_3_points and no_extra_harmful


def plot(metrics: dict) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [2, 1]}
    )
    categories = ["correct", "harmless", "harmful"]
    width = 0.38

    for i, model in enumerate(MODELS):
        positions = [c + (i - 0.5) * width for c in range(len(categories))]
        values = [metrics[model][c] for c in categories]
        bars = left.bar(
            positions, values, width - 0.02, label=model, color=COLORS[model]
        )
        left.bar_label(bars, padding=2)
    left.set_xticks(
        range(len(categories)), ["Correct", "Harmless error", "Harmful error"]
    )
    left.set_ylabel("Rows (N/A excluded)")
    left.set_title(f"Segmentation results ({metrics['base']['scored']} scored rows)")
    left.legend(frameon=False)

    names = list(MODELS)
    speeds = [metrics[m]["ms_per_sentence"] for m in names]
    bars = right.bar(names, speeds, 0.6, color=[COLORS[m] for m in names])
    right.bar_label(bars, fmt="%.1f ms", padding=2)
    right.set_ylabel("ms per sentence (CPU)")
    right.set_title("Speed")

    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


def metrics_table(metrics: dict) -> str:
    base, tiny = metrics["base"], metrics["tiny"]
    rows = [
        ("Scored rows (N/A excluded)", base["scored"], tiny["scored"]),
        ("Correct", base["correct"], tiny["correct"]),
        ("Accuracy", f"{base['accuracy']:.1f}%", f"{tiny['accuracy']:.1f}%"),
        ("Harmful errors", base["harmful"], tiny["harmful"]),
        ("Harmless errors", base["harmless"], tiny["harmless"]),
        (
            f"Accuracy, trap rows ({base['trap_scored']})",
            f"{base['trap_accuracy']:.1f}%",
            f"{tiny['trap_accuracy']:.1f}%",
        ),
        (
            f"Accuracy, sample rows ({base['sample_scored']})",
            f"{base['sample_accuracy']:.1f}%",
            f"{tiny['sample_accuracy']:.1f}%",
        ),
        (
            "ms per sentence (CPU)",
            f"{base['ms_per_sentence']:.1f}",
            f"{tiny['ms_per_sentence']:.1f}",
        ),
        ("Parameters", f"{base['params'] / 1e6:.1f}M", f"{tiny['params'] / 1e6:.1f}M"),
    ]
    lines = ["| Metric | base | tiny |", "|---|---|---|"]
    lines += [f"| {name} | {b} | {t} |" for name, b, t in rows]
    return "\n".join(lines)


def errors_table(df: pd.DataFrame) -> str:
    errors = df[(df["base_label"] == "N") | (df["tiny_label"] == "N")]
    lines = [
        "| Excel row | Word | Wrong in | Base split | Tiny split | Correct split | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in errors.iterrows():
        wrong_in = [m for m in MODELS if r[f"{m}_label"] == "N"]
        correct_split = r["correct_split"] or r["base_split"]
        note = r["base_note"] if r["base_label"] == "N" else r["tiny_note"]
        lines.append(
            f"| {r['excel_row']} | {r['word']} | {' + '.join(wrong_in)} | {r['base_split']} | "
            f"{r['tiny_split']} | {correct_split} | {note} |"
        )
    return "\n".join(lines)


def write_report(df: pd.DataFrame, metrics: dict, table: str) -> None:
    base, tiny = metrics["base"], metrics["tiny"]
    n_na = int((df["base_label"] == "N/A").sum())
    chosen = "tiny" if prefer_tiny(base, tiny) else "base"
    speedup = base["ms_per_sentence"] / tiny["ms_per_sentence"]

    report = f"""# Segmentation check: results

We checked how DictaBERT-joint (base and tiny) splits Hebrew prefixes on {len(df)} words from our customer-service cases \
({int((~df["is_trap"]).sum())} random words + {int(df["is_trap"].sum())} trap words); {n_na} rows could not be matched, \
so {base["scored"]} rows were scored. Base got {base["accuracy"]:.1f}% right with {base["harmful"]} harmful error(s); \
tiny got {tiny["accuracy"]:.1f}% with {tiny["harmful"]} harmful error(s), and runs at {tiny["ms_per_sentence"]:.1f} ms \
per sentence vs. {base["ms_per_sentence"]:.1f} ms for base on CPU.

{table}

![Base vs. tiny: errors and speed](model_comparison.png)

## Does it pass?

> **Pass:** ≥ 90% correct and ≤ 2 harmful errors → use as is.
> **Fix:** 3–7 harmful errors → add those words to a never-split list + "unsure → keep whole word".
> **Rethink:** > 7 harmful errors or < 80% correct → fine-tune or try another segmenter.

- **base:** {base["accuracy"]:.1f}% correct, {base["harmful"]} harmful → **{decision(base)}**
- **tiny:** {tiny["accuracy"]:.1f}% correct, {tiny["harmful"]} harmful → **{decision(tiny)}**

The {n_na} N/A rows (matching failed) are left out of all numbers.

## Which model?

> **Tiny vs. base:** prefer tiny if it's within 3 points of base and has no extra harmful errors.

- Accuracy gap: {base["accuracy"] - tiny["accuracy"]:+.1f} points (base − tiny)
- Harmful errors: base {base["harmful"]}, tiny {tiny["harmful"]}
- Speed: base {base["ms_per_sentence"]:.1f} ms/sentence ({base["params"] / 1e6:.1f}M params), \
tiny {tiny["ms_per_sentence"]:.1f} ms/sentence ({tiny["params"] / 1e6:.1f}M params), {speedup:.1f}× faster

**Outcome: {chosen}.**

## Errors

{errors_table(df)}

## Ideas to improve

1. Fix the 2 N/A rows: a prefix joined to a number or abbreviation with "-" or "״" (מ-72, לד״ר) isn't matched as one word. Handle these in the matching step.
2. Add a small never-split / never-delete list for fixed words the model gets wrong (מיד, בשם).
3. Split stacked prefix blocks into single letters ourselves (וה → ו + ה).
4. Fine-tuning is not worth it now: 1 harmful error in 138 rows is within noise, and fine-tuning would need hundreds of hand-labeled sentences.

## Caveats

- {base["scored"]} scored rows, so accuracy is only good to about ±3–4 points.
- The data is synthetic customer-service text.
- Labels come mostly from one annotator.

## Our conclusion

TODO: write our conclusion.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    labels = load_labels()
    metrics = {}
    for model in MODELS:
        print(f"Timing {model} model on {len(labels)} rows...")
        metrics[model] = score(labels, model) | time_model(labels, model)

    table = metrics_table(metrics)
    plot(metrics)
    write_report(labels, metrics, table)

    print()
    print(table)
    print(f"\nWrote {REPORT_PATH}\nWrote {FIGURE_PATH}")
