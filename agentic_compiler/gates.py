"""Static check -> compile -> tests -> Volta, plus mode-dependent feedback."""
from __future__ import annotations
import ast, json, os, re, subprocess, sys, tempfile
from pathlib import Path
from . import volta

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"torch", "triton", "triton.language", "math"}


def static_check(src: str) -> str | None:
    """Cheap contract check. Not a security sandbox: run on disposable Colab."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"line {e.lineno}: syntax error: {e.msg}"
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
               [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        for m in mods:
            if m not in ALLOWED:
                return f"line {n.lineno}: import of '{m}' is not allowed"
        if isinstance(n, ast.Name) and n.id in {"open", "exec", "eval", "__import__"}:
            return f"line {n.lineno}: '{n.id}' is not allowed"
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "softmax" not in fns:
        return "must define a plain Python function softmax(x)"
    if "@triton.jit" not in src:
        return "no @triton.jit kernel found"
    return None


def run_worker(src: str, timeout: int = 300) -> dict:
    with tempfile.TemporaryDirectory() as d:
        k, out = Path(d, "candidate.py"), Path(d, "out.json")
        k.write_text(src, encoding="utf-8")
        env = {a: b for a, b in os.environ.items() if "KEY" not in a and "TOKEN" not in a}
        try:
            p = subprocess.run([sys.executable, "-m", "agentic_compiler.worker", str(k), str(out)],
                               cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
            stderr = p.stderr
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "run", "error": {"type": "Timeout", "message": f"{timeout}s"}}
        if out.exists() and out.stat().st_size:
            res = json.loads(out.read_text())
        else:
            res = {"ok": False, "stage": "run", "error": {"type": "Crash", "message": stderr[-1500:]}}
    if not res["ok"]:   # MLIR prints located diagnostics on stderr, not in the exception
        diag = [l.replace(str(k), "kernel.py") for l in stderr.splitlines()
                if re.search(r"\b(error|remark):", l)]
        if diag:
            res["diagnostics"] = diag[:10]
    return res


def evaluate(src: str, volta_always: bool = False) -> dict:
    err = static_check(src)
    if err:
        return {"ok": False, "stage": "static", "error": {"type": "Contract", "message": err},
                "tests_pass": False, "volta": None}
    res = run_worker(src)
    res["tests_pass"] = res["ok"]
    # Volta always runs on passing candidates so every mode can be scored by it;
    # feedback() decides whether the agent gets to see the verdict.
    # volta_always: also check kernels that compiled but failed the tests (suite only).
    compiled_ok = res.get("compiled") and all("ptx" in c for c in res["compiled"])
    res["volta"] = volta.check_all(res["compiled"]) if res["ok"] or (volta_always and compiled_ok) else None
    return res


def accepted(res: dict, mode: str) -> bool:
    if mode != "full":
        return res["tests_pass"]
    return res["tests_pass"] and res["volta"]["verdict"] == "proved"


def feedback(res: dict, mode: str) -> str:
    if mode == "iterative":     # black box: pass/fail, raw error, runtime
        if res["ok"]:
            return f"Tests passed. Latency: {res['latency_us']:.1f} us. Make it faster."
        e = res.get("error")
        return f"Failed at {res['stage']}: " + (e["message"][:800] if e else "output mismatch")
    fb = {k: res[k] for k in ("stage", "error", "diagnostics", "failures", "resources", "bench",
                              "latency_us") if k in res}
    fb["tests_pass"] = res["tests_pass"]
    if mode == "full" and res["volta"]:
        fb["volta"] = res["volta"]
    return json.dumps(fb, indent=1) + (
        "\nAll enabled gates passed. Make it faster." if accepted(res, mode)
        else "\nFix the failing gate.")
