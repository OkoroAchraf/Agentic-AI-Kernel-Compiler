"""Summarize an experiment directory into the report's tables.

    python -m agentic_compiler.analyze runs/exp2 > results.md
"""
from __future__ import annotations
import json, re, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

MODES = ("oneshot", "iterative", "compiler", "full")


def load(root: Path) -> dict[str, list[dict]]:
    runs = defaultdict(list)
    for f in sorted(root.glob("*/run.json")):
        r = json.loads(f.read_text())
        r["dir"] = f.parent.name
        rs = f.parent / "rescore.json"
        if rs.exists():          # re-checked verdicts for kernels Volta could not handle at run time
            for i, v in json.loads(rs.read_text()).items():
                h = r["history"][int(i)]
                h["volta_at_run"], h["volta"] = h["volta"], v
        runs[r["mode"]].append(r)
    return runs


def verdict(h: dict) -> str | None:
    return (h.get("volta") or {}).get("verdict")


def reason(h: dict) -> str:
    """Short label for why Volta could not decide."""
    shapes = (h.get("volta") or {}).get("shapes") or []
    d = next((s.get("detail", "") for s in shapes if s["verdict"] != "proved"), "")
    for pat, label in [(r"exactly one kernel launch", "multiple launches"),
                       (r"neither x nor the returned", "extra tensor argument"),
                       (r"callable grids", "callable grid"),
                       (r"cannot match launch arguments", "param mismatch"),
                       (r"footprint|elements written vs", "rows per program differ"),
                       (r"not a structured-CTA|is symbolic", "data-dependent control/index"),
                       (r"timeout", "timeout"),
                       (r"Unsupported instruction: (\w+)", None)]:
        m = re.search(pat, d)
        if m:
            return label or f"unsupported instruction {m[1]}"
    return d[:80] or "unknown"


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def repair(root: Path):
    """Repair experiment: each run starts from a buggy kernel that passes the tests."""
    rs = []
    for f in sorted(root.glob("*/run.json")):
        r = json.loads(f.read_text())
        r.setdefault("bug", f.parent.name.split("__")[0])
        rs.append(r)
    modes = [m for m in MODES if any(r["mode"] == m for r in rs)]

    def fixed_at(r):                 # first attempt whose kernel passes tests AND is proved
        return next((h["iter"] + 1 for h in r["history"] if h["tests_pass"] and verdict(h) == "proved"), None)

    def shipped(r):                  # what the mode would deliver: its best accepted kernel
        b = r["best"]
        if not b:
            return "none"
        return {"proved": "correct", "rejected": "BUGGY"}.get(verdict(r["history"][b["iter"]]), "unverified")

    out = [f"# Repair experiment: {root}\n",
           "Each run starts from a seeded bug that passes every test; only Volta rejects it.\n",
           "| Mode | Runs | Produced a proved kernel | Mean attempts to first proved "
           "| Shipped correct | Shipped BUGGY | Shipped unverified | Shipped nothing "
           "| Test-passing kernels Volta rejected | Median shipped µs |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in modes:
        g = [r for r in rs if r["mode"] == m]
        fx = [fixed_at(r) for r in g if fixed_at(r)]
        c = Counter(shipped(r) for r in g)
        out.append(f"| {m} | {len(g)} | {len(fx)}/{len(g)} | {fmt(statistics.mean(fx)) if fx else '-'} "
                   f"| {c['correct']} | {c['BUGGY']} | {c['unverified']} | {c['none']} "
                   f"| {sum(1 for r in g for h in r['history'] if h['tests_pass'] and verdict(h) == 'rejected')} "
                   f"| {fmt(statistics.median(lat)) if (lat := [r['best']['latency_us'] for r in g if r['best']]) else '-'} |")
    bugs = sorted({r["bug"] for r in rs})
    out += ["\n## Runs that shipped a correct kernel, per bug\n",
            "| Bug | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for b in bugs:
        cells = []
        for m in modes:
            g = [r for r in rs if r["mode"] == m and r["bug"] == b]
            cells.append(f"{sum(shipped(r) == 'correct' for r in g)}/{len(g)}")
        out.append(f"| `{b}` | " + " | ".join(cells) + " |")
    print("\n".join(out))


def main(root: str):
    if any("__" in d.name for d in Path(root).iterdir()):
        return repair(Path(root))
    runs = load(Path(root))
    out = [f"# Results: {root}\n"]

    out.append("## Per mode\n")
    out.append("| Mode | Runs | Runs with accepted kernel | Mean attempts to first accept "
               "| Best latency µs (median over runs) | Best overall µs | Best is Volta-proved |")
    out.append("|---|---|---|---|---|---|---|")
    for m in MODES:
        rs = runs.get(m, [])
        if not rs:
            continue
        ok = [r for r in rs if r["best"]]
        first = [r["first_accepted_iter"] + 1 for r in rs if r["first_accepted_iter"] is not None]
        lat = [r["best"]["latency_us"] for r in ok]
        proved = sum(1 for r in ok if verdict(r["history"][r["best"]["iter"]]) == "proved")
        out.append(f"| {m} | {len(rs)} | {len(ok)}/{len(rs)} | {fmt(statistics.mean(first)) if first else '-'} "
                   f"| {fmt(statistics.median(lat)) if lat else '-'} | {fmt(min(lat)) if lat else '-'} "
                   f"| {proved}/{len(ok)} |")

    out.append("\n## Where attempts stopped\n")
    stages = ["static", "load", "compile", "test", "bench"]
    out.append("| Mode | Attempts | " + " | ".join(stages) + " |")
    out.append("|---|---|" + "---|" * len(stages))
    for m in MODES:
        hs = [h for r in runs.get(m, []) for h in r["history"]]
        if hs:
            c = Counter(h["stage"] for h in hs)
            out.append(f"| {m} | {len(hs)} | " + " | ".join(str(c[s]) for s in stages) + " |")

    out.append("\n## Volta on kernels that passed the tests\n")
    out.append("Volta runs on every test-passing kernel in every mode; only `full` mode "
               "shows the verdict to the agent.\n")
    out.append("| Mode | Test-passing | proved | rejected (tests missed a bug) | unsupported | error |")
    out.append("|---|---|---|---|---|---|")
    tot = Counter()
    for m in MODES:
        hs = [h for r in runs.get(m, []) for h in r["history"] if h["tests_pass"]]
        if hs:
            c = Counter(verdict(h) for h in hs)
            tot.update(c)
            out.append(f"| {m} | {len(hs)} | {c['proved']} | {c['rejected']} | {c['unsupported']} | {c['error']} |")
    out.append(f"| **all** | {sum(tot.values())} | {tot['proved']} | {tot['rejected']} "
               f"| {tot['unsupported']} | {tot['error']} |")

    rej = [(r["dir"], h) for m in MODES for r in runs.get(m, []) for h in r["history"]
           if h["tests_pass"] and verdict(h) == "rejected"]
    if rej:
        out.append("\n### Rejected kernels (inspect each: real bug, or modeling artifact?)\n")
        for d, h in rej:
            s = next(s for s in h["volta"]["shapes"] if s["verdict"] == "rejected")
            out.append(f"- `{d}/cand_{h['iter']:02d}.py`: {s.get('kind')}: {s['detail'][:120]}")

    unsup = Counter(reason(h) for m in MODES for r in runs.get(m, []) for h in r["history"]
                    if h["tests_pass"] and verdict(h) == "unsupported")
    if unsup:
        out.append("\n### Why Volta could not decide\n")
        out.append("| Reason | Kernels |\n|---|---|")
        out += [f"| {k} | {v} |" for k, v in unsup.most_common()]

    resc = [(r["dir"], h) for m in MODES for r in runs.get(m, []) for h in r["history"] if "volta_at_run" in h]
    if resc:
        out.append(f"\n{len(resc)} kernel(s) were re-checked after fixing argument matching "
                   "(`rescore.json`); the tables use the re-checked verdicts. In `full` mode the "
                   "agent saw the original `unsupported` verdict.")
    aliased = sum(1 for m in MODES for r in runs.get(m, []) for h in r["history"] if h.get("aliased"))
    out.append(f"\nLauncher auto-aliased to `softmax` in {aliased} attempt(s).")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/exp2")
