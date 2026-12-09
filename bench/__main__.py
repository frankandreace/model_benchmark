"""Benchmark runner.

    python -m bench list                       # benchmarks in config + every inspect_evals task
    python -m bench prefetch [--images]        # download datasets (and sandbox images) ahead of time
    python -m bench run -m a,b -b hle,gdpval [-j judge] [--user-sim model] [--limit N]
    python -m bench run -m a --deterministic                 # only benchmarks graded by a program
    python -m bench run -m a --bench proteingym --sample 20 --seed 7   # 20 random samples, reproducible
    python -m bench report                     # results/summary.csv + table
"""

from __future__ import annotations

import argparse
import sys

from bench import config


def main() -> None:
    p = argparse.ArgumentParser(prog="bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list configured models, benchmarks and all inspect_evals tasks")

    pf = sub.add_parser("prefetch", help="download datasets and optionally sandbox images")
    pf.add_argument("-b", "--benchmarks", default="all")
    pf.add_argument("--images", action="store_true", help="also pull/build sandbox images (large)")

    r = sub.add_parser("run", help="run benchmarks against models")
    r.add_argument("-m", "--models", required=True, help="comma-separated names from models.yaml")
    r.add_argument("-b", "--benchmarks", "--bench",
                   help="comma-separated names from benchmarks.yaml, or 'all' (default with --deterministic)")
    r.add_argument("--deterministic", action="store_true",
                   help="only benchmarks scored by a program (tests, exact match, validators): "
                        "no judge or simulated-user model; mixed benchmarks run their program-graded part")
    r.add_argument("-j", "--judge", help="judge model name (default: default_judge in benchmarks.yaml)")
    r.add_argument("--user-sim", help="simulated-user model for τ²-bench (default: default_user_sim)")
    r.add_argument("--limit", type=int, help="only run the first N samples (smoke test)")
    r.add_argument("--sample", type=int, metavar="N",
                   help="run N randomly drawn samples of each benchmark task (per task for multi-task benchmarks)")
    r.add_argument("--seed", type=int, default=0,
                   help="random seed for --sample (default 0); same seed = same samples")
    r.add_argument("--epochs", type=int, help="repeat each sample N times")
    r.add_argument("--run-name", help="log sub-folder (default: timestamp); reuse it to resume")
    r.add_argument("-T", action="append", default=[], metavar="BENCH.ARG=VALUE",
                   help="override a task arg, e.g. -T hle.only_hle_verified_gold=true")

    rep = sub.add_parser("report", help="summarise logs into a table")
    rep.add_argument("--log-dir", default="logs")
    rep.add_argument("--out", default="results/summary.csv")

    args = p.parse_args()
    try:
        dispatch(args)
    finally:
        _give_back_outputs()


def _give_back_outputs() -> None:
    """The container runs as root; hand output folders back to the project owner."""
    import os
    from pathlib import Path

    st = os.stat(".")
    if os.geteuid() != 0 or st.st_uid == 0:
        return
    for d in ("logs", "results", "gdpval_hf_upload", ".home"):
        for root, dirs, files in os.walk(d):
            for name in [root, *(os.path.join(root, f) for f in dirs + files)]:
                try:
                    os.lchown(name, st.st_uid, st.st_gid)
                except OSError:
                    pass


def dispatch(args: argparse.Namespace) -> None:
    if args.cmd == "list":
        from bench.prefetch import list_all
        list_all()
    elif args.cmd == "prefetch":
        from bench.prefetch import prefetch
        prefetch(config.select_benchmarks(args.benchmarks), images=args.images)
    elif args.cmd == "run":
        from bench.run import run
        if not args.benchmarks and not args.deterministic:
            raise SystemExit("run: pass -b/--bench <names|all> or --deterministic")
        if args.sample is not None and args.limit is not None:
            raise SystemExit("run: --sample and --limit both pick samples; use one")
        benchmarks = config.select_benchmarks(args.benchmarks or "all")
        if args.deterministic:
            benchmarks = config.deterministic_only(benchmarks)
        ok = run(
            model_names=[m.strip() for m in args.models.split(",") if m.strip()],
            benchmarks=benchmarks,
            helpers={"judge": args.judge, "user_sim": args.user_sim},
            limit=args.limit,
            sample=args.sample,
            seed=args.seed,
            epochs=args.epochs,
            run_name=args.run_name,
            overrides=args.T,
        )
        sys.exit(0 if ok else 1)
    elif args.cmd == "report":
        from bench.report import report
        report(args.log_dir, args.out)


if __name__ == "__main__":
    main()
