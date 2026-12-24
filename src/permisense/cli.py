"""Command line: `permisense <command>`."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .config import get_settings


def _apps(text: str) -> int:
    """A number of apps; 0 stands for all."""
    if text != "all" and not (text.isdigit() and int(text)):
        raise argparse.ArgumentTypeError("must be a number above 0, or 'all'")
    return 0 if text == "all" else int(text)


def _dollars(text: str) -> float:
    try:
        amount = float(text)
    except ValueError:
        amount = 0.0
    if not 0 < amount < float("inf"):   # this also refuses "nan", which would switch the limit off
        raise argparse.ArgumentTypeError("must be an amount above 0, such as 2.50")
    return amount


def _dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def cmd_prepare(args):
    from .data import prepare

    s = get_settings()
    if not s.raw_csv.exists():
        sys.exit(f"Missing {s.raw_csv}. Run: python scripts/download_data.py")
    ds = prepare(s, seed=args.seed)
    print(json.dumps(ds.stats, indent=2))


def cmd_baselines(args):
    from . import data, evaluate, robustness

    s = get_settings()
    ds = data.load(s)
    res = evaluate.run_baselines(ds, save_to=s.detector_file, k=s.neighbors)
    out = {"dataset": ds.stats, "test": res["test"]}
    for name, m in res["test"].items():
        print(f"{name:22s} acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  rec {m['recall']:.3f}  "
              f"f1 {m['f1']:.3f} [{m['f1_ci95'][0]:.3f}-{m['f1_ci95'][1]:.3f}]")
    if not args.quick:
        print("Playing the attacks against the model (about a minute)...")
        detector = res["models"]["detector"]
        out["attacks"] = robustness.attacks(ds, res["models"]["random_forest"], detector)
        out["review"] = robustness.review(ds, detector)
        out["familiarity"] = robustness.familiarity(ds, detector)
        out["leakage_check"] = evaluate.leakage_check(s.raw_csv)
        _dump(out, s.results_dir / "baselines.json")
        print("Saved. `permisense report` turns the numbers into results/REPORT.md.")


def cmd_eval_llm(args):
    from . import data, evaluate
    from .llm import MODES, ClaudeAnalyst
    from .models import THRESHOLD

    s = get_settings()
    ds = data.load(s)
    model = args.model or s.model
    modes = [m.strip() for m in args.modes.split(",")]
    for m in modes:
        if m not in MODES:
            sys.exit(f"unknown mode {m!r}; choose from {', '.join(MODES)}")
    idx = evaluate.stratified_sample(ds.test.y, args.n or len(ds.test), seed=args.seed)
    analyst = ClaudeAnalyst(ds.catalog, evaluate.examples_for(ds), model, args.effort, timeout=120, max_retries=6)
    cache = evaluate.ResultCache(s.results_dir / "llm_cache" / f"{model}.jsonl")

    jobs = evaluate.make_jobs(ds, analyst, modes, idx, s.neighbors)
    costs = [j.cost for j in jobs if cache.get(j.key) is None]
    print(f"Model {model}, effort {args.effort}: {len(idx)} test apps ({int(ds.test.y[idx].sum())} malware) x "
          f"{len(modes)} modes = {len(jobs)} questions, {len(jobs) - len(costs)} of them already answered")
    if None in costs:
        sys.exit(f"No price is known for {model}, so the cost cannot be limited. Add its price to PRICES in llm.py first.")
    print(f"Estimated cost: about ${sum(costs):.2f}. Spending limit: ${args.max_usd:.2f} (change it with --max-usd).")
    if sum(costs) > args.max_usd:
        print("That is more than the limit, so the run would stop early. It can be continued later.")
    if not args.yes:
        print("Nothing was sent. Add --yes to really ask Claude.")
        return
    problem = analyst.check()   # free
    if problem:
        sys.exit(problem)

    res = evaluate.run_llm(ds, analyst, modes, idx, cache, k=s.neighbors, workers=args.workers, max_usd=args.max_usd)
    models = evaluate.run_baselines(ds, k=s.neighbors)["models"]
    for mode, r in res["modes"].items():
        rows = np.array(r["answered_indices"], dtype=int)
        if len(rows):
            X, y = ds.test.X[rows], ds.test.y[rows]
            r["baselines_same_apps"] = {name: evaluate.score_model(m, X, y) for name, m in models.items()}
            r["second_opinion"] = evaluate.second_opinion(y, models["detector"].score(X) >= THRESHOLD, r["says_malware"])
        m = r["metrics"]
        print(f"{mode:10s} answered {r['answered']}, refused {r['refused']}, failed {r['failed']}, "
              f"not asked {r['not_asked']}" + (f"  acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  "
              f"rec {m['recall']:.3f}  f1 {m['f1']:.3f}  cost ${r['cost_usd'] or 0:.2f}" if m else ""))
    _dump({"model": model, "effort": args.effort, "n_sampled": int(len(idx)), "seed": args.seed,
           "sample_malware": int(ds.test.y[idx].sum()), **res}, s.results_dir / f"llm_{model}.json")


def cmd_report(args):
    from .report import write_report

    path = write_report(get_settings())
    print(f"wrote {path}")


def _wait_a_moment():
    """Loading the libraries and the model takes a while, and silence looks like a crash."""
    print("Starting PermiSense, this takes about 10 seconds...", file=sys.stderr, flush=True)


def cmd_serve(args):
    _wait_a_moment()
    from .app import create_app

    app = create_app()
    if args.host not in ("127.0.0.1", "localhost"):
        print(f"WARNING: listening on {args.host} makes the API reachable from other machines.")
    app.run(host=args.host, port=args.port, debug=False)


def cmd_analyze(args):
    _wait_a_moment()
    from .engine import Engine

    eng = Engine.from_settings(get_settings(), use_llm=not args.no_llm)
    try:
        vec = eng.catalog.vector(args.features, strict=True)
    except KeyError as e:
        sys.exit(e.args[0])
    rep = eng.analyze(vec, mode=args.mode, save=False)
    print(json.dumps(rep, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="permisense",
                                description="Android malware triage: a tested model decides, Claude explains")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare", help="clean, de-duplicate and split the dataset")
    a.add_argument("--seed", type=int, default=42)
    a.set_defaults(fn=cmd_prepare)

    a = sub.add_parser("baselines", help="train the model, score it next to the plain ones, and attack it")
    a.add_argument("--quick", action="store_true", help="only train and score; skip the attacks and save no results")
    a.set_defaults(fn=cmd_baselines)

    a = sub.add_parser("eval-llm", help="score Claude on held-out test apps (costs API credits)")
    a.add_argument("--n", type=_apps, default=500, help="number of test apps, or 'all'")
    a.add_argument("--modes", default="zero_shot,few_shot,rag")
    a.add_argument("--model", default=None)
    a.add_argument("--effort", default="low")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--max-usd", type=_dollars, default=5.0, help="stop before spending more than this (default: 5)")
    a.add_argument("--yes", action="store_true", help="really ask Claude; without this nothing is sent")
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
    try:
        args.fn(args)
    except FileNotFoundError as e:   # no data yet; the message says what to run first
        sys.exit(str(e))


if __name__ == "__main__":
    main()
