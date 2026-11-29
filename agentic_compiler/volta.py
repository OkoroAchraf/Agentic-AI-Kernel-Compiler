"""Volta gate. Verdicts: proved | rejected | unsupported | error.

Only `proved` passes. `unsupported` means Volta could not decide, which is not
evidence of a bug and must be counted separately in the evaluation.
"""
from __future__ import annotations
import os, shutil, subprocess, tempfile
from pathlib import Path
from . import ptx as P

_BUGS = ("data race", "deadlock", "out-of-bounds", "misaligned", "uninitialized", "is undefined")


def classify(rc: int, out: str) -> dict:
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    errors = [l for l in lines if l.startswith(("error", "Reason:"))]
    if rc == 0 and "EQUIVALENT" in lines:
        return {"verdict": "proved", "detail": "equal to softmax over the reals"}
    for i, l in enumerate(lines):
        if l.startswith("NOT EQUIVALENT"):
            return {"verdict": "rejected", "kind": "not_equivalent",
                    "detail": "; ".join(lines[i:i + 11])}
    msg = "; ".join(errors) or "\n".join(lines[-5:])
    if "reference kernel:" in msg:
        return {"verdict": "error", "detail": msg}
    low = msg.lower()
    if any(b in low for b in _BUGS):
        return {"verdict": "rejected", "kind": "memory_or_sync", "detail": msg}
    if "footprint" in low or "elements written vs" in low:
        return {"verdict": "unsupported", "kind": "footprint",
                "detail": msg + " (program 0 must write whole rows, M / grid rows per program)"}
    return {"verdict": "unsupported", "detail": msg[:1500]}


def check(c: dict, timeout: int = 180) -> dict:
    """c: one captured launch from worker.py."""
    exe = os.environ.get("VOLTA_BIN") or shutil.which("volta")
    if not exe:
        return {"verdict": "error", "detail": "volta binary not found; set VOLTA_BIN"}
    n_rows, n_cols = c["n_rows"], c["n_cols"]
    tag = {"n_cols": n_cols}
    try:
        if c.get("error"):
            raise P.PtxError(c["error"])
        name, types = P.entry_params(c["ptx"])
        params = P.volta_params(c["args"], types)
        if "ptr:x" not in params or "ptr:y" not in params:
            raise P.PtxError("kernel must read x and write the returned tensor directly")
        adapted = P.adapt_for_volta(c["ptx"])
    except P.PtxError as e:
        return {"verdict": "unsupported", "detail": str(e), **tag}
    programs = 1
    for g in c["grid"]:
        programs *= g
    rows = -(-n_rows // programs)           # rows computed by program 0
    ref_src = P.reference_softmax(rows, n_cols, types, params.index("ptr:x"), params.index("ptr:y"))
    size, grid = n_cols * n_rows, ",".join(map(str, c["grid"]))
    with tempfile.TemporaryDirectory() as d:
        ref, opt = Path(d, "ref.ptx"), Path(d, "opt.ptx")
        ref.write_text(ref_src)
        opt.write_text(adapted)
        cmd = [exe, "--no-log-file", "compare", str(ref), str(opt), "--kernel1", "softmax_ref",
               "--kernel2", name, "-b", "1", "-g", grid,
               "--block2", str(P.block_size(c["ptx"], 32 * c["num_warps"])), "--grid2", grid,
               "--array", f"x:0x100000000:4:{size}:in",
               "--array", f"y:0x200000000:4:{size}:out",
               "--array", "scratch:0x300000000:4:64:in",
               "--dyn-shared", str(c["shared"]), "--check-array", "y", "--no-profile"]
        for p in params:
            cmd += ["--param", p]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            r = classify(p.returncode, p.stdout + "\n" + p.stderr)
        except subprocess.TimeoutExpired:
            r = {"verdict": "unsupported", "detail": f"timeout after {timeout}s"}
    return {**r, **tag}


def check_all(compiled: list[dict]) -> dict:
    res = [check(c) for c in compiled]
    for v in ("rejected", "error", "unsupported"):
        if any(r["verdict"] == v for r in res):
            return {"verdict": v, "shapes": res}
    return {"verdict": "proved" if res else "error", "shapes": res}
