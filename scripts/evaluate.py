"""Run every capture through the classifier, fast, and report what changed.

    python scripts/evaluate.py                  first 12 s of each capture, compare to baseline
    python scripts/evaluate.py --full           whole captures
    python scripts/evaluate.py --only 470-608   captures whose name contains this
    python scripts/evaluate.py --save-baseline  accept the current results as the baseline
    python scripts/evaluate.py --json out.json  also write the full results

No radio, server or browser needed. Uses the timestamps in the recording rather than
the wall clock, so it runs as fast as the CPU allows and gives the same answer every time.
Spur calibration is deliberately not applied: this is what a new user would see.

Exit code: 0 = nothing worse than the baseline, 1 = more suspect results than the baseline
(or a capture newly failed), 2 = bad arguments. "Suspect" is a sanity check, not ground truth.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent.parent


def suspects(item: dict, entry_bw: dict, bin_hz: float) -> list[str]:
    """Results that are physically implausible, whatever is really on the air."""
    out = []
    lim = entry_bw.get(item["label"].split(" (")[0].split(" near")[0])
    if "TV station (RF" in item["label"]:
        lim = (4000, 7000)
    elif item["label"].startswith("FM radio station"):
        lim = (80, 500)
    if lim and not item["band"]:
        if bin_hz <= lim[0] * 1e3 / 2 and item["bw"] < 0.5 * lim[0] * 1e3:
            out.append("too narrow")
        if item["bw"] > max(3 * lim[1] * 1e3, 6 * bin_hz):
            out.append("too wide")
    if item["alert"]:
        out.append("alert")
    return out


def run_capture(job: tuple) -> dict:
    root, path, seconds = job
    sys.path.insert(0, root)
    from specdash.assembler import SweepAssembler
    from specdash.classify import SignalClassifier
    from specdash.sources import ReplaySource

    name, t_start = Path(path).name, time.perf_counter()
    try:
        asm, clf = SweepAssembler(), SignalClassifier()
        t0 = t = None
        n = 0
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                sweep = asm.feed(line)
                if sweep is None:
                    continue
                t = ReplaySource._ts(line)
                if t is None:
                    raise ValueError("no timestamp in recording")
                t0 = t if t0 is None else t0
                sweep.t = t
                clf.update(sweep)
                n += 1
                # slow full-span sweeps need more time to gather enough of them
                if seconds and t - t0 >= seconds and n >= 25:
                    break
        if not n:
            raise ValueError("no complete sweeps")
        entry_bw = {e["name"].split(" (")[0]: e["bw_khz"] for e in clf.guide.entries if "bw_khz" in e}
        items = []
        for it in clf.snapshot(max_items=1000)["items"]:
            if not it["active"]:
                continue
            items.append({"label": it["label"], "mhz": round(it["f"] / 1e6, 2), "bw_khz": round(it["bw"] / 1e3),
                          "snr": it["snr_db"], "conf": it["confidence"], "behavior": it["behavior"],
                          "suspect": suspects(it, entry_bw, clf.bin_hz)})
        items.sort(key=lambda i: (i["mhz"], i["label"]))
        return {"name": name, "sweeps": n, "span_s": round(t - t0, 1), "bin_khz": round(clf.bin_hz / 1e3, 1),
                "secs": round(time.perf_counter() - t_start, 2), "items": items}
    except Exception as e:
        return {"name": name, "error": f"{type(e).__name__}: {e}", "items": [], "secs": 0}


def diff(old: list, new: list) -> tuple[list, list]:
    """Pair items by label and nearby frequency; return (gone, added)."""
    gone, left = [], list(new)
    for o in old:
        tol = max(0.1, o["bw_khz"] / 2000)
        m = min((x for x in left if x["label"] == o["label"] and abs(x["mhz"] - o["mhz"]) <= tol),
                key=lambda x: abs(x["mhz"] - o["mhz"]), default=None)
        if m:
            left.remove(m)
        else:
            gone.append(o)
    return gone, left


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline classifier evaluation against recorded captures")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="project folder")
    ap.add_argument("--baseline", type=Path, help="default: eval/baseline-quick.json or baseline-full.json")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    base_path = a.baseline or a.root / "eval" / f"baseline-{'full' if a.full else 'quick'}.json"
    caps = [p for d in ("samples", "recordings") for p in sorted((a.root / d).glob("*.csv*")) if a.only in p.name]
    if not caps:
        print(f"No captures match in {a.root}")
        return 2
    if a.save_baseline and a.only:
        print("--save-baseline needs all captures; drop --only")
        return 2

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one process per core already
    t0 = time.perf_counter()
    caps.sort(key=lambda p: -p.stat().st_size)           # longest first packs the cores better
    with ProcessPoolExecutor(max(1, a.jobs)) as ex:
        res = sorted(ex.map(run_capture, [(str(a.root), str(p), 0 if a.full else 12) for p in caps]),
                     key=lambda r: r["name"])
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else None

    worse = failed = 0
    print(f"{'capture':<44}{'signals':>8}{'high':>6}{'suspect':>9}{'was':>5}")
    for r in res:
        if r.get("error"):
            known = "error" in (base or {}).get(r["name"], {})
            failed += not known
            print(f"{r['name']:<44} FAILED{' (known)' if known else ''} {r['error']}")
            continue
        s = sum(bool(i["suspect"]) for i in r["items"])
        entry = (base or {}).get(r["name"], {})
        if "error" in entry:
            print(f"{r['name']:<44} FIXED: failed in the baseline, works now")
        old = entry.get("items")
        was = sum(bool(i["suspect"]) for i in old) if old is not None else None
        worse += was is not None and s > was
        print(f"{r['name']:<44}{len(r['items']):>8}{sum(i['conf'] == 'High' for i in r['items']):>6}{s:>9}"
              f"{'-' if was is None else was:>5}")
        if old is not None:
            gone, added = diff(old, r["items"])
            for sign, group in (("-", gone), ("+", added)):
                for i in group[:8]:
                    print(f"    {sign} {i['mhz']} MHz {i['label']} ({i['bw_khz']} kHz, {i['conf']}) {' '.join(i['suspect'])}")
                if len(group) > 8:
                    print(f"    {sign} ...and {len(group) - 8} more")
    total = sum(bool(i["suspect"]) for r in res for i in r["items"])
    print(f"\n{len(res)} captures, {total} suspect results, {time.perf_counter() - t0:.1f} s"
          + ("" if base else "  (no baseline yet: --save-baseline)"))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.save_baseline:
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text(json.dumps({r["name"]: {"error": r["error"]} if r.get("error") else {"items": r["items"]}
                                         for r in res}, indent=1), encoding="utf-8")
        n_err = sum(bool(r.get("error")) for r in res)
        print(f"Baseline saved: {base_path}" + (f" ({n_err} recorded as a known failure)" if n_err else ""))
        return 0
    return 1 if worse or failed else 0


if __name__ == "__main__":
    sys.exit(main())
