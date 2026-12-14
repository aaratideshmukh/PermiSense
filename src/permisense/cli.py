"""Command line: `permisense <command>`."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .config import get_settings


def _dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def cmd_prepare(args):
    from .data import prepare

    s = get_settings()
    if not s.raw_csv.exists():
        sys.exit(f"Missing {s.raw_csv}. Run: python scripts/download_data.py")
    ds = prepare(s, seed=args.seed)
    print(json.dumps(ds.stats, indent=2))


def cmd_baselines(args):
    from . import data, evaluate

    s = get_settings()
    ds = data.load(s)
    res = evaluate.run_baselines(ds, models_dir=s.processed_dir / "models", k=s.neighbors)
    out = {"test": res["test"], "dataset": ds.stats}
    if not args.skip_leakage:
        out["leakage_check"] = evaluate.leakage_check(s.raw_csv)
    _dump(out, s.results_dir / "baselines.json")
    for name, m in res["test"].items():
        print(f"{name:22s} acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  rec {m['recall']:.3f}  "
              f"f1 {m['f1']:.3f} [{m['f1_ci95'][0]:.3f}-{m['f1_ci95'][1]:.3f}]")
    if "leakage_check" in out:
        lc = out["leakage_check"]
        print(f"naive split (duplicates leak): rf acc {lc['naive_split_random_forest']['accuracy']:.3f}, "
              f"f1 {lc['naive_split_random_forest']['f1']:.3f}; "
              f"{lc['naive_test_rows_with_exact_copy_in_train']:.0%} of naive test rows have a copy in train")


def cmd_eval_llm(args):
    from . import data, evaluate
    from .llm import MODES, ClaudeAnalyst

    s = get_settings()
    ds = data.load(s)
    model = args.model or s.model
    modes = [m.strip() for m in args.modes.split(",")]
    for m in modes:
        if m not in MODES:
            sys.exit(f"unknown mode {m!r}; choose from {MODES}")
    n = len(ds.test) if args.n == "all" else int(args.n)
    idx = evaluate.stratified_sample(ds.test.y, n, seed=args.seed)
    est = evaluate.estimate_cost(model, len(idx) * len(modes))
    print(f"Model {model}, effort {args.effort}; {len(idx)} test apps "
          f"({int(ds.test.y[idx].sum())} malware) x {len(modes)} modes = {len(idx) * len(modes)} calls")
    if est is not None:
        print(f"Estimated cost before caching: about ${est:.2f} (cached results are free)")
    if not args.yes:
        print("Dry run. Add --yes to make the API calls.")
        return

    analyst = ClaudeAnalyst(ds.catalog, evaluate.examples_for(ds), model, args.effort)
    cache = evaluate.ResultCache(s.results_dir / "llm_cache" / f"{model}.jsonl")
    res = evaluate.run_llm(ds, analyst, modes, idx, cache, k=s.neighbors, workers=args.workers)
    fit = evaluate.run_baselines(ds, k=s.neighbors)["models"]
    for mode, r in res.items():
        r["baselines_same_apps"] = evaluate.baselines_on_subset(fit, ds, np.array(r["answered_indices"], dtype=int))
    out = {"model": model, "effort": args.effort, "n_sampled": int(len(idx)), "seed": args.seed,
           "sample_malware": int(ds.test.y[idx].sum()), "modes": res}
    _dump(out, s.results_dir / f"llm_{model}.json")
    for mode, r in res.items():
        m = r["metrics"]
        if m:
            print(f"{mode:10s} answered {r['answered']}/{r['answered'] + r['refused'] + r['failed']}  "
                  f"acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  rec {m['recall']:.3f}  f1 {m['f1']:.3f}  "
                  f"cost ${r['cost_usd'] or 0:.2f}")
        else:
            print(f"{mode:10s} no answers (refused {r['refused']}, failed {r['failed']})")


def cmd_report(args):
    from .report import write_report

    path = write_report(get_settings())
    print(f"wrote {path}")


def cmd_serve(args):
    from .app import create_app

    app = create_app()
    if args.host not in ("127.0.0.1", "localhost"):
        print(f"WARNING: listening on {args.host} makes the API reachable from other machines.")
    app.run(host=args.host, port=args.port, debug=False)


def cmd_analyze(args):
    from .engine import Engine

    eng = Engine.from_settings(get_settings(), use_llm=not args.no_llm)
    vec = eng.catalog.vector(args.features, strict=True)
    rep = eng.analyze(vec, mode=args.mode, save=False)
    print(json.dumps(rep, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="permisense", description="LLM-powered Android malware triage")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare", help="clean, de-duplicate and split the dataset")
    a.add_argument("--seed", type=int, default=42)
    a.set_defaults(fn=cmd_prepare)

    a = sub.add_parser("baselines", help="train and score the classic models")
    a.add_argument("--skip-leakage", action="store_true")
    a.set_defaults(fn=cmd_baselines)

    a = sub.add_parser("eval-llm", help="score Claude on held-out test apps (costs API credits)")
    a.add_argument("--n", default="500", help="number of test apps, or 'all'")
    a.add_argument("--modes", default="zero_shot,few_shot,rag")
    a.add_argument("--model", default=None)
    a.add_argument("--effort", default="low")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--yes", action="store_true", help="actually make the API calls")
    a.set_defaults(fn=cmd_eval_llm)

    a = sub.add_parser("report", help="write results/REPORT.md from the saved results")
    a.set_defaults(fn=cmd_report)

    a = sub.add_parser("serve", help="run the API and web console")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=5000)
    a.set_defaults(fn=cmd_serve)

    a = sub.add_parser("analyze", help="analyse one app given its feature names")
    a.add_argument("features", nargs="+")
    a.add_argument("--mode", default="rag")
    a.add_argument("--no-llm", action="store_true")
    a.set_defaults(fn=cmd_analyze)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
