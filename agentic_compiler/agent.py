"""Generate / revise loop. Modes: oneshot, iterative, compiler (no Volta), full."""
from __future__ import annotations
import argparse, ast, json, re, time
from pathlib import Path
from . import gates, llm

MODES = ("oneshot", "iterative", "compiler", "full")
# Seeded bugs that pass the tests and only Volta rejects (runs/suite.md).
REPAIR_BUGS = ("bug_epsilon", "bug_clamp", "bug_log2e_rounded", "bug_temperature", "bug_finite_pad")
SYSTEM = ("You write Triton GPU kernels. Reply with exactly one ```python code block "
          "containing the whole module: a @triton.jit kernel, and a plain Python function "
          "`softmax(x)` that launches it and returns the output tensor. No text outside the block.")
TASK = """Reference (x is a contiguous float32 CUDA tensor of shape (M, N)):

def softmax(x):
    return torch.softmax(x, dim=1)

Write an equivalent, fast Triton implementation.
- Any M, N >= 1, inputs up to magnitude about 1000. Do not modify x.
- Import only torch, triton, triton.language, math.
- The launcher must be named exactly `softmax` (not triton_softmax or similar).
- softmax(x) launches exactly one kernel, once, with a tuple grid. Its tensor arguments
  are only x and the output. Each program computes whole rows.
- Use tl.exp. No data-dependent branches, indices, or atomics.
- Pad masked loads with -float("inf"), not a large finite sentinel such as -1e30.
"""


def extract(text: str) -> str:
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    if not blocks:
        return text
    whole = [b for b in blocks if "@triton.jit" in b and "def softmax(" in b]
    if whole:
        return max(whole, key=len)
    # Kernel and launcher often come in separate blocks; join the Python ones.
    py = [b for b in blocks if "@triton.jit" in b or "def softmax(" in b or "import " in b]
    return "\n\n".join(py or blocks)


def add_alias(src: str) -> tuple[str, str | None]:
    """If the launcher has another name (e.g. triton_softmax), alias it as softmax.

    Only when exactly one plain top-level function mentions softmax and takes one
    argument, so the choice is unambiguous. Returns (source, aliased name or None).
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if any(f.name == "softmax" for f in fns):
        return src, None
    cands = [f.name for f in fns if "softmax" in f.name.lower() and not f.decorator_list
             and len(f.args.args) == 1]
    if len(cands) != 1:
        return src, None
    return src + f"\n\ndef softmax(x):\n    return {cands[0]}(x)\n", cands[0]


REPAIR = ("\nAn existing implementation is below, with the feedback from our checks. "
          "Return an improved version: correct first, then fast.")


def run(mode: str, budget: int, out: Path, chat=llm.chat, evaluate=gates.evaluate,
        start: str | None = None) -> dict:
    """start: optional seed kernel source (repair experiment). The agent sees it and
    its gate feedback for this mode as if it were its own previous attempt."""
    out.mkdir(parents=True, exist_ok=True)
    base = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK + (REPAIR if start else "")}]
    msgs, best, history = list(base), None, []
    seed = None
    if start is not None:
        res0 = evaluate(start)
        seed = {"tests_pass": res0["tests_pass"], "volta": res0["volta"], "latency_us": res0.get("latency_us")}
        msgs = base + [{"role": "assistant", "content": f"```python\n{start}```"},
                       {"role": "user", "content": gates.feedback(res0, mode)}]
    for i in range(1 if mode == "oneshot" else budget):
        t = time.time()
        reply = chat(msgs)
        src, aliased = add_alias(extract(reply))
        res = evaluate(src)
        ok = gates.accepted(res, mode)
        rec = {"iter": i, "accepted": ok, "stage": res["stage"], "tests_pass": res["tests_pass"],
               "volta": res["volta"], "latency_us": res.get("latency_us"),
               "aliased": aliased, "error": res.get("error"), "failures": res.get("failures"), "reply": reply, "secs": time.time() - t}
        history.append(rec)
        (out / f"cand_{i:02d}.py").write_text(src, encoding="utf-8")
        if ok and (best is None or rec["latency_us"] < best["latency_us"]):
            best = {"iter": i, "latency_us": rec["latency_us"], "src": src}
        print(f"[{mode}] {i}: stage={res['stage']} tests={res['tests_pass']} "
              f"volta={(res['volta'] or {}).get('verdict')} us={rec['latency_us']} accepted={ok}", flush=True)
        # Bounded context: best so far plus the latest attempt and its feedback.
        note = ""
        if best and best["iter"] != i:
            note = f"\nBest accepted so far ({best['latency_us']:.1f} us):\n```python\n{best['src']}```"
        msgs = base + [{"role": "assistant", "content": f"```python\n{src}```"},
                       {"role": "user", "content": gates.feedback(res, mode) + note}]
        summary = {"mode": mode, "seed": seed, "history": history, "best": best,
                   "first_accepted_iter": next((h["iter"] for h in history if h["accepted"]), None)}
        (out / "run.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="run gates on kernel files (no LLM)")
    e.add_argument("files", nargs="+")
    a = sub.add_parser("agent")
    a.add_argument("--mode", choices=MODES, default="full")
    a.add_argument("--budget", type=int, default=6)
    a.add_argument("--out", default="runs/full")
    r = sub.add_parser("rescore", help="re-run Volta on test-passing kernels the run marked unsupported")
    r.add_argument("root")
    p = sub.add_parser("repair", help="start from seeded buggy kernels; compare modes")
    p.add_argument("--bugs", nargs="+", default=list(REPAIR_BUGS))
    p.add_argument("--modes", nargs="+", choices=MODES, default=["compiler", "full"])
    p.add_argument("--budget", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="runs/repair")
    x = sub.add_parser("experiment", help="every mode x repeats")
    x.add_argument("--budget", type=int, default=6)
    x.add_argument("--repeats", type=int, default=3)
    x.add_argument("--out", default="runs/exp")
    o = ap.parse_args()
    if o.cmd == "eval":
        for f in o.files:
            r = gates.evaluate(Path(f).read_text())
            Path("runs/ptx").mkdir(parents=True, exist_ok=True)
            for c in r.pop("compiled", []):
                Path(f"runs/ptx/{Path(f).stem}_{c['n_cols']}.ptx").write_text(c.get("ptx") or c["error"])
            print(f"== {f}\n" + json.dumps(r, indent=1))
    elif o.cmd == "rescore":
        # Writes rescore.json beside run.json; the original results stay as recorded.
        for f in sorted(Path(o.root).glob("*/run.json")):
            run_ = json.loads(f.read_text())
            new = {}
            for h in run_["history"]:
                if h["tests_pass"] and (h["volta"] or {}).get("verdict") == "unsupported":
                    r = gates.evaluate((f.parent / f"cand_{h['iter']:02d}.py").read_text(encoding="utf-8"))
                    new[h["iter"]] = r["volta"]
                    print(f.parent.name, h["iter"], (r["volta"] or {}).get("verdict"), flush=True)
            if new:
                (f.parent / "rescore.json").write_text(json.dumps(new, indent=1))
    elif o.cmd == "repair":
        from .suite import path
        for k in range(o.repeats):          # repeat-major so partial runs stay balanced
            for b in o.bugs:
                for m in o.modes:
                    d = Path(o.out, f"{b}__{m}_{k}")
                    if (d / "done").exists():
                        continue            # resumable after a disconnect
                    print(f"=== {d.name}", flush=True)
                    r = run(m, o.budget, d, start=path(b).read_text())
                    r["bug"] = b
                    (d / "run.json").write_text(json.dumps(r, indent=1))
                    (d / "done").touch()
    elif o.cmd == "agent":
        run(o.mode, o.budget, Path(o.out))
    else:
        for m in MODES:
            for k in range(o.repeats):
                run(m, o.budget, Path(o.out, f"{m}_{k}"))


if __name__ == "__main__":
    main()
