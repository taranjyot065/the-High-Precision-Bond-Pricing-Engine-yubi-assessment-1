import argparse
import json
import pathlib

from . import bench
from .engine import format_report, load, run_snapshot


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bondpricer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("price", help="price a market snapshot JSON")
    r.add_argument("input")
    r.add_argument("--out", default="outputs/results.json")
    d = sub.add_parser("demo", help="price sample data then run a short benchmark")
    d.add_argument("--bench-n", type=int, default=20000)
    b = sub.add_parser("bench")
    b.add_argument("-n", type=int, default=20000)
    a = ap.parse_args(argv)
    if a.cmd in ("price", "demo"):
        path = a.input if a.cmd == "price" else "data/sample_market.json"
        out = a.out if a.cmd == "price" else "outputs/results.json"
        res = run_snapshot(load(path))
        print(format_report(res))
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text(json.dumps(res, indent=2, sort_keys=True))
        print(f"\nwrote {out}")
    if a.cmd == "demo":
        print()
        bench.main(a.bench_n)
    if a.cmd == "bench":
        bench.main(a.n)


if __name__ == "__main__":
    main()
