"""Shape experiment: benchmark the best kernel from each mode across many sizes.

    python -m agentic_compiler.shapes --runs runs/exp2 runs/repair --out runs/shapes

For each mode, picks the fastest kernel that mode shipped (its `best`) across every
run under --runs, plus the hand-written baseline, and times each against
torch.softmax on a grid of shapes. Each kernel runs in its own process. Writes
shapes.json, shapes.md (tables) and shapes.png (bandwidth vs width).
"""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODES = ("oneshot", "iterative", "compiler", "full")
# Width sweep at fixed rows (includes non-powers of two), then row sweep at fixed width.
WIDTH_SWEEP = [(4096, n) for n in (128, 256, 512, 1000, 1024, 2048, 3000, 4096, 8192, 16384)]
ROW_SWEEP = [(m, 1024) for m in (1, 16, 256, 1024, 16384)]
SHAPES = WIDTH_SWEEP + [s for s in ROW_SWEEP if s not in WIDTH_SWEEP]


# ---------------------------------------------------------------- worker side
def bench_one(path: str, out: str):
    import importlib.util, torch
    spec = importlib.util.spec_from_file_location("k", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def timeit(f, reps=100):
        for _ in range(10):
            f()
        torch.cuda.synchronize()
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(reps):
                f()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) / reps * 1e6)
        return sorted(ts)[len(ts) // 2]

    rows = []
    for m, n in SHAPES:
        r = {"shape": [m, n]}
        try:
            torch.manual_seed(0)
            x = torch.randn(m, n, device="cuda") * 10
            y = mod.softmax(x)
            torch.cuda.synchronize()
            r["correct"] = bool(torch.allclose(y, torch.softmax(x, 1), rtol=1e-3, atol=1e-5))
            r["us"] = timeit(lambda: mod.softmax(x))
            r["torch_us"] = timeit(lambda: torch.softmax(x, 1))
        except Exception as e:                      # e.g. too large for one block
            r["error"] = f"{type(e).__name__}: {str(e)[:150]}"
        rows.append(r)
        Path(out).write_text(json.dumps(rows))      # partial results survive a crash


# ---------------------------------------------------------------- driver side
def pick(roots: list[str]) -> list[tuple[str, Path, str]]:
    """(label, kernel file, Volta verdict) for the baseline and each mode's fastest shipped kernel."""
    found = {}
    for root in roots:
        if not Path(root).exists():
            print(f"skipping missing {root}", flush=True)
            continue
        for f in Path(root).glob("*/run.json"):
            r = json.loads(f.read_text())
            b = r.get("best")
            if not b:
                continue
            v = (r["history"][b["iter"]].get("volta") or {}).get("verdict")
            if (f.parent / "rescore.json").exists():
                v = (json.loads((f.parent / "rescore.json").read_text()).get(str(b["iter"])) or {}).get("verdict", v)
            if r["mode"] not in found or b["latency_us"] < found[r["mode"]][0]:
                found[r["mode"]] = (b["latency_us"], f.parent / f"cand_{b['iter']:02d}.py", v)
    out = [("baseline", ROOT / "kernels/baseline.py", "proved")]
    out += [(m, found[m][1], found[m][2]) for m in MODES if m in found]
    return out


def table(res: dict) -> str:
    labels = list(res)
    lines = ["| Shape | torch µs | " + " | ".join(f"{l} µs" for l in labels) + " |",
             "|---|---|" + "---|" * len(labels)]
    for i, (m, n) in enumerate(SHAPES):
        t = next((res[l]["rows"][i].get("torch_us") for l in labels
                  if i < len(res[l]["rows"]) and "torch_us" in res[l]["rows"][i]), None)
        cells = []
        for l in labels:
            r = res[l]["rows"][i] if i < len(res[l]["rows"]) else {"error": "crashed"}
            if "us" not in r:
                cells.append("fail")
            else:
                cells.append(f"{r['us']:.1f}" + ("" if r["correct"] else " WRONG")
                             + (f" ({t / r['us']:.2f}x)" if t else ""))
        lines.append(f"| {m}×{n} | {t:.1f} | " if t else f"| {m}×{n} | - | ")
        lines[-1] += " | ".join(cells) + " |"
    return "\n".join(lines)


def plot(res: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Reference categorical order (dataviz palette); torch is the neutral reference line.
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    idx = [i for i, s in enumerate(SHAPES) if s in WIDTH_SWEEP]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

    def gbps(m, n, us):
        return 2 * m * n * 4 / (us * 1e-6) / 1e9    # read x + write y, fp32

    first = next(iter(res.values()))["rows"]
    tx = [SHAPES[i][1] for i in idx if "torch_us" in first[i]]
    ty = [gbps(*SHAPES[i], first[i]["torch_us"]) for i in idx if "torch_us" in first[i]]
    ax.plot(tx, ty, color="#8a8984", lw=2, ls="--", label="torch.softmax")
    for c, (label, r) in zip(colors, res.items()):
        pts = [(SHAPES[i][1], gbps(*SHAPES[i], r["rows"][i]["us"])) for i in idx
               if i < len(r["rows"]) and "us" in r["rows"][i]]
        if pts:
            ax.plot(*zip(*pts), color=c, lw=2, marker="o", ms=4, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Row width N (rows = 4096)")
    ax.set_ylabel("Effective bandwidth (GB/s)")
    ax.set_title("Softmax bandwidth on T4 (peak ≈ 320 GB/s)", loc="left")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/exp2", "runs/repair"])
    ap.add_argument("--out", default="runs/shapes")
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    o = ap.parse_args()
    if o.worker:
        return bench_one(*o.worker)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for label, path, verdict in pick(o.runs):
        print(f"== {label}: {path} (Volta: {verdict})", flush=True)
        tmp = tempfile.mktemp(suffix=".json")
        p = subprocess.run([sys.executable, "-m", "agentic_compiler.shapes", "--worker", str(Path(path).resolve()), tmp],
                           cwd=ROOT, capture_output=True, text=True, timeout=1800)
        rows = json.loads(Path(tmp).read_text()) if Path(tmp).exists() else []
        if p.returncode:
            print(p.stderr[-500:], flush=True)
        res[label] = {"file": str(path), "volta": verdict, "rows": rows}
        (out / "shapes.json").write_text(json.dumps(res, indent=1))
    md = ["# Shape experiment\n", "Kernels: " + "; ".join(
        f"`{l}` = {Path(r['file']).parent.name}/{Path(r['file']).name} (Volta: {r['volta']})"
        for l, r in res.items()), "\nµs per call (speedup vs torch.softmax). WRONG = fails allclose at that shape.\n",
          table(res)]
    (out / "shapes.md").write_text("\n".join(md))
    print("\n".join(md))
    plot(res, out / "shapes.png")
    print(f"\nplot: {out / 'shapes.png'}")


if __name__ == "__main__":
    main()
