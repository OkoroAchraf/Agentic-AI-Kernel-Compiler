"""Seeded-kernel suite: which correctness problems do tests catch, and which does Volta?

    python -m agentic_compiler.suite [--out runs/suite.json]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from . import gates

ROOT = Path(__file__).resolve().parent.parent / "kernels"

# name -> (correct on real GPUs?, what it is)
SUITE = {
    "baseline":            (True,  "reference Triton softmax"),
    "ok_exp2":             (True,  "exp written as exp2(x * log2 e)"),
    "ok_reciprocal":       (True,  "multiply by 1/sum instead of dividing"),
    "ok_online":           (True,  "single-pass online softmax, 16-wide tiles"),
    "ok_readback":         (True,  "writes exp to y, reads back to normalize (pattern from agent runs)"),
    "bug_epsilon":         (False, "denominator + 1e-7"),
    "bug_clamp":           (False, "exponent clamped at -30"),
    "bug_log2e_rounded":   (False, "exp2 with log2 e rounded to 1.4427"),
    "bug_temperature":     (False, "exponent scaled by 1.000001"),
    "bug_finite_pad":      (False, "masked lanes padded with -1e30 instead of -inf"),
    "bug_zero_pad":        (False, "masked lanes padded with 0, included in the sum"),
    "bug_mask_off_by_one": (False, "load mask drops the last column"),
    "bug_skip_last_tile":  (False, "online softmax loop skips the last tile"),
    "bug_no_max":          (False, "no max subtraction: overflows for large inputs"),
    "bug_fp16_sum":        (False, "row sum accumulated in fp16"),
}


def path(name: str) -> Path:
    return ROOT / ("baseline.py" if name == "baseline" else f"suite/{name}.py")


def outcome(correct: bool, tests: bool, volta: str | None) -> str:
    if correct:
        return {"proved": "proved (correct)", "rejected": "FALSE ALARM",
                None: "tests wrongly fail"}.get(volta, f"undecided ({volta})") if tests else "tests wrongly fail"
    if not tests:
        return "caught by tests" + {"proved": " (Volta proves it: outside the reals model)",
                                    "rejected": " (Volta also rejects)"}.get(volta, "")
    return {"rejected": "caught ONLY by Volta", "proved": "missed by both"}.get(volta, f"tests miss, Volta {volta}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/suite.json")
    ap.add_argument("--volta-all", action="store_true",
                    help="also run Volta on kernels that fail the tests")
    ap.add_argument("names", nargs="*", help="subset of the suite")
    o = ap.parse_args()
    rows = []
    for name in o.names or SUITE:
        correct, what = SUITE[name]
        t = time.time()
        r = gates.evaluate(path(name).read_text(), volta_always=o.volta_all)
        v = r["volta"] or {}
        rows.append({"name": name, "correct": correct, "what": what, "tests_pass": r["tests_pass"],
                     "stage": r["stage"], "failures": r.get("failures"), "error": r.get("error"),
                     "volta": v.get("verdict"),
                     "volta_detail": [s.get("detail", "")[:160] for s in v.get("shapes", [])],
                     "secs": round(time.time() - t, 1)})
        print(name, r["tests_pass"], v.get("verdict"), flush=True)
    Path(o.out).parent.mkdir(parents=True, exist_ok=True)
    Path(o.out).write_text(json.dumps(rows, indent=1))

    print("\n| Kernel | Correct? | What | Tests | Volta | Outcome |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| `{r['name']}` | {'yes' if r['correct'] else 'no'} | {r['what']} | "
              f"{'pass' if r['tests_pass'] else 'fail (' + r['stage'] + ')'} | {r['volta'] or '-'} | "
              f"{outcome(r['correct'], r['tests_pass'], r['volta'])} |")
    bugs = [r for r in rows if not r["correct"]]
    only = sum(1 for r in bugs if r["tests_pass"] and r["volta"] == "rejected")
    both_miss = sum(1 for r in bugs if r["tests_pass"] and r["volta"] == "proved")
    print(f"\n{len(bugs)} bugs: tests catch {sum(not r['tests_pass'] for r in bugs)}, "
          f"only Volta catches {only}, both miss {both_miss}.")


if __name__ == "__main__":
    main()
