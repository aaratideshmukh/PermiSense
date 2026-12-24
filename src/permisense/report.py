"""Turn the saved JSON results into results/REPORT.md."""

from __future__ import annotations

import json
from pathlib import Path

from .config import Settings
from .robustness import CLOSE, TRIES, alarms_that_are_real

NAMES = {
    "detector": "**PermiSense model** (forest trained on hidden malware too)",
    "majority_class": "Always 'benign' (majority class)",
    "logistic_regression": "Logistic regression",
    "random_forest": "Plain random forest",
    "knn_vote_k5": "Similar-app vote (k=5, retrieval only)",
    "zero_shot": "Claude, instructions only",
    "few_shot": "Claude + worked examples",
    "rag": "Claude + examples + similar apps (RAG)",
}
HEAD = ("| Method | Apps | Accuracy | Precision | Recall | F1 (95% CI) | False-positive rate | ROC-AUC |\n"
        "|---|---|---|---|---|---|---|---|")


def _row(name: str, m: dict) -> str:
    low, high = m["f1_ci95"]
    auc = f"{m['roc_auc']:.3f}" if "roc_auc" in m else "–"
    return (f"| {NAMES.get(name, name)} | {m['n']} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} ({low:.2f}–{high:.2f}) | {m['false_positive_rate']:.3f} | {auc} |")


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:.0%}"


def _data(st: dict) -> list[str]:
    return ["## Data", "",
            f"- Raw rows: {st['raw_rows']:,}; rows with missing values dropped: {st['dropped_missing_values']}",
            f"- Exact duplicate rows removed: {st['duplicate_rows_removed']:,}; feature vectors with both labels "
            f"dropped: {st['conflicting_vectors_dropped']} ({st['rows_in_conflicting_vectors']} rows)",
            f"- Unique apps kept: {st['unique_samples']:,} ({st['unique_malware']:,} malware, "
            f"{st['unique_benign']:,} benign)",
            f"- Split (stratified, seed {st['seed']}): train {st['train_size']:,} / val {st['val_size']:,} / "
            f"test {st['test_size']:,} (test malware: {st['test_malware']})", ""]


def _models(b: dict) -> list[str]:
    lines = ["## Models on the full test split", "", HEAD, *(_row(n, m) for n, m in b["test"].items()), ""]
    if "attacks" in b:
        lines += ["## Can it be fooled?", "",
                  "Share of the test malware still caught when harmless features are added to it. Nothing is removed, "
                  "because the malware needs what it has. Hiding is tried "
                  f"{TRIES} times, each time inside other randomly chosen normal apps, and the average is shown. "
                  "\"Or sent to a person\" counts apps the report flags for a check.",
                  "", "| Attack | Plain forest | PermiSense model | Caught or sent to a person |", "|---|---|---|---|"]
        lines += [f"| {name} | {_pct(a['plain_forest'])} | {_pct(a['detector'])} | {_pct(a['detector_or_person'])} |"
                  for name, a in b["attacks"].items()]
        lines.append("")
    if "review" in b:
        r = b["review"]
        lines += ["## Does it ask for a person when it should?", "",
                  f"- It sends {r['flagged_share']:.0%} of the test apps to a person (without asking Claude).",
                  f"- {r['mistakes_flagged']} of its {r['mistakes']} mistakes are among them, including "
                  f"{r['missed_malware_flagged']} of the {r['missed_malware']} malware apps it missed.",
                  f"- On the apps it does not flag, it is right {r['accuracy_when_not_flagged']:.1%} of the time.", ""]
    if "familiarity" in b:
        lines += ["## Familiar and unfamiliar apps", "",
                  f"A test app is familiar if it differs from some training app in at most {CLOSE} of the 215 features.",
                  "", "| Test apps | Share | Accuracy | Recall | False-positive rate |", "|---|---|---|---|---|"]
        lines += [f"| {name.capitalize()} | {m['share']:.0%} | {m['accuracy']:.3f} | {m['recall']:.3f} | "
                  f"{m['false_positive_rate']:.3f} |" for name, m in b["familiarity"].items()]
        lines.append("")
    if "detector" in b["test"]:
        m = b["test"]["detector"]
        lines += ["## When malware is rare", "",
                  f"In this test {m['confusion']['tp'] + m['confusion']['fn']} of {m['n']:,} apps are malware. "
                  "On a real phone or store it is far rarer, and then most alarms are false:", ""]
        lines += [f"- If {share:.0%} of all apps are malware, {_pct(alarms_that_are_real(m['recall'], m['false_positive_rate'], share))} "
                  "of the apps it calls malware really are." for share in (0.10, 0.01)]
        lines.append("")
    if "leakage_check" in b:
        lc = b["leakage_check"]
        nm = lc["naive_split_random_forest"]
        lines += ["## Why de-duplication matters", "",
                  f"With a careless random split of the raw rows, {lc['naive_test_rows_with_exact_copy_in_train']:.0%} "
                  "of test rows have an exact copy in the training data, and a plain random forest appears to score "
                  f"accuracy {nm['accuracy']:.3f} / F1 {nm['f1']:.3f}. The de-duplicated numbers above are the honest ones.", ""]
    return lines


def _claude(r: dict) -> list[str]:
    lines = [f"## Claude ({r['model']}, effort {r['effort']})", "",
             f"Stratified sample of {r['n_sampled']} test apps ({r['sample_malware']} malware), seed {r['seed']}. "
             "Each block compares Claude with the other models **on exactly the same apps**.", ""]
    if r.get("stopped"):
        lines += [f"**This run stopped early:** {r['stopped']}.", ""]
    for mode, res in r["modes"].items():
        total = sum(res[k] for k in ("answered", "refused", "failed", "not_asked"))
        cost = f", cost ${res['cost_usd']:.2f}" if res.get("cost_usd") is not None else ""
        lines += [f"### {NAMES.get(mode, mode)}", "",
                  f"Answered {res['answered']} of {total} (refused {res['refused']}, failed {res['failed']}, "
                  f"not asked {res['not_asked']}){cost}.", ""]
        m = res["metrics"]
        if not m:
            continue
        lines += [HEAD, _row(mode, m), *(_row(n, b) for n, b in res["baselines_same_apps"].items()), "",
                  f"- If every unanswered app counted as a mistake, Claude's accuracy would be "
                  f"{m['accuracy_if_unanswered_are_wrong']:.3f}.",
                  f"- {m['names_missing_features']:.0%} of its answers name a feature the app does not have, and "
                  f"{m['contradicts_itself']:.0%} contradict their own probability."]
        s = res["second_opinion"]
        lines += [f"- As a second opinion: it disagrees with the PermiSense model on {s['disagreements']} of {s['apps']} "
                  f"apps, and that points a person to {s['model_mistakes_caught']} of the model's "
                  f"{s['model_mistakes']} mistakes.", ""]
    return lines


def write_report(settings: Settings) -> Path:
    rd = settings.results_dir
    lines = ["# PermiSense evaluation report", "",
             "Generated by `permisense report`. Malware is the positive class. "
             "All models were trained on the training split only and scored on held-out test apps.", ""]
    if (rd / "baselines.json").exists():
        b = json.loads((rd / "baselines.json").read_text(encoding="utf-8"))
        lines += _data(b["dataset"]) + _models(b)
    for path in sorted(rd.glob("llm_*.json")):
        lines += _claude(json.loads(path.read_text(encoding="utf-8")))
    out = rd / "REPORT.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return out
