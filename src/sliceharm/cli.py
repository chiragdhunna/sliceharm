from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from sliceharm import __version__
from sliceharm.bench import run_bench
from sliceharm.find import find
from sliceharm.router import Router


def _find(args) -> int:
    with open(args.table, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, names = list(reader), list(reader.fieldnames or [])
    skip = {args.full, args.small, *args.ignore}
    if missing := (skip | set(args.text)) - set(names):
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    scores = []
    for column in (args.full, args.small):
        try:
            scores.append([float(r[column]) for r in rows])
        except (TypeError, ValueError):
            raise ValueError(f"column {column} must contain only numbers") from None
    table = {n: [r[n] or "" for r in rows] for n in names if n not in skip}
    report = find(
        *scores, table, args.text, args.allowed, args.alpha, args.smallest, args.depth, args.top
    )
    print(f"{report.examples:,} examples, average loss {report.average_harm * 100:+.1f} points")
    print(f"searched {report.searched:,} groups on one half, tested {report.tested} on the other")
    if not report.harmed:
        print(f"\nPASS: no group confirmed to lose more than {args.allowed * 100:g} points.")
    else:
        print(f"\nFAIL: these groups lose more than {args.allowed * 100:g} points")
        for s in report.harmed:
            print(f"  {s.harm * 100:5.1f} points  {s}  ({s.size} examples, p = {s.p_value:.1g})")
    if args.router:
        Router.from_report(report).save(args.router)
        print(f"\nwrote {args.router}: send these groups to the full model")
    return 1 if report.harmed else 0


def _bench(args) -> int:
    result = run_bench(10 if args.quick else args.repeats)
    for r in result["adult"].values():
        print(f"\n{r['what']}")
        print(
            f"  accuracy {r['accuracy_full']:.1%} -> {r['accuracy_small']:.1%}, "
            f"{r['accuracy_routed']:.1%} with {r['sent_to_full']:.0%} sent to the full model"
        )
        for g in r["groups"]:
            print(f"  {g['full']:.0%} -> {g['small']:.0%}  {g['group']} ({g['people']} people)")
    print("\nPlanted harm in one group of about 6%")
    for harm, r in result["planted"].items():
        print(
            f"  {float(harm):.0%}: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in r.items())
        )
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sliceharm", description="Find the groups a compressed model quietly makes worse"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("find", help="search a CSV file; exit 1 if a group is harmed")
    p.add_argument("table")
    p.add_argument("--full", default="full", help="column with the full model's score")
    p.add_argument("--small", default="small", help="column with the compressed model's score")
    p.add_argument("--text", action="append", default=[], help="free text column; repeatable")
    p.add_argument("--ignore", action="append", default=[], help="column to leave out; repeatable")
    p.add_argument("--allowed", type=float, default=0.02, help="average loss that is acceptable")
    p.add_argument("--alpha", type=float, default=0.05, help="chance of any false alarm")
    p.add_argument("--smallest", type=int, default=30)
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--top", type=int, default=10, help="how many groups to confirm")
    p.add_argument("--router", help="write routing rules to this JSON file")
    p.set_defaults(run=_find)
    p = sub.add_parser("bench", help="run the recorded and planted benchmarks")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--out")
    p.set_defaults(run=_bench)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError) as error:
        print(f"sliceharm: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
