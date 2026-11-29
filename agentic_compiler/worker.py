"""Runs one candidate in its own process: python -m agentic_compiler.worker KERNEL OUT.json

Stages: load -> compile (PTX + resources) -> test -> bench. Stops at first failure.
"""
from __future__ import annotations
import importlib.util, inspect, json, math, sys, time, traceback

VERIFY = [(2, 16), (2, 37)]                                     # exact, then tail-masked
TESTS = [(1, 1), (4, 7), (3, 37), (128, 1024), (16, 3000), (16, 4096)]
BENCH = [(1024, 256), (4096, 1024), (512, 4096)]


def field(meta, name, default):
    v = meta.get(name, default) if isinstance(meta, dict) else getattr(meta, name, default)
    return default if v is None else v


def install_capture(log):
    """Record every Triton launch made by the candidate's softmax(x)."""
    from triton.runtime.jit import JITFunction
    orig = JITFunction.run

    def run(self, *args, **kw):
        k = orig(self, *args, **kw)
        if log is not None and run.on:
            log.append((self.fn, args, kw, k))
        return k
    run.on = False
    JITFunction.run = run
    return run


def describe(launches, x, y):
    """Turn one captured launch into what the Volta gate needs (JSON-safe)."""
    import torch
    if len(launches) != 1:
        return {"error": f"expected exactly one kernel launch, saw {len(launches)}"}
    fn, args, kw, k = launches[0]
    grid = kw.get("grid")
    if callable(grid):
        return {"error": "callable grids are not supported by the Volta gate"}
    sig = inspect.signature(fn)
    bound = sig.bind(*args, **{a: b for a, b in kw.items() if a in sig.parameters})
    bound.apply_defaults()
    # Which params Triton compiled in as constants (absent from the PTX). Read it
    # from the compiled kernel when this Triton version exposes it.
    tsig = getattr(getattr(k, "src", None), "signature", None)
    folded = {n for n, t in tsig.items() if t == "constexpr"} if isinstance(tsig, dict) else None
    out = []
    for name, v in bound.arguments.items():
        if v is None or "constexpr" in str(sig.parameters[name].annotation):
            continue
        if folded is not None and name in folded:
            continue
        if isinstance(v, torch.Tensor):
            which = "y" if v.data_ptr() == y.data_ptr() else "x" if v.data_ptr() == x.data_ptr() else None
            if which is None:
                return {"error": f"argument {name} is neither x nor the returned tensor"}
            out.append({"kind": "ptr", "value": which})
        elif isinstance(v, int):
            # known=True: the folding info above is authoritative for this arg
            out.append({"kind": "int", "value": int(v), "known": folded is not None})
        elif isinstance(v, float):
            out.append({"kind": "float", "value": v})
        else:
            return {"error": f"argument {name} has unsupported type {type(v).__name__}"}
    return {"ptx": k.asm["ptx"], "args": out, "grid": [int(g) for g in grid],
            "num_warps": int(field(k.metadata, "num_warps", 4)),
            "shared": int(field(k.metadata, "shared", 0))}


def main(path, out_path):
    res = {"stage": "load", "ok": False}
    try:
        import torch
        launches = []
        cap = install_capture(launches)
        spec = importlib.util.spec_from_file_location("candidate", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["candidate"] = mod
        spec.loader.exec_module(mod)
        fn, dev = mod.softmax, "cuda"
        if type(fn).__name__ == "JITFunction":
            raise TypeError("`softmax` must be a plain Python function; rename the @triton.jit kernel")

        res["stage"] = "compile"
        res["compiled"] = []
        for r, n in VERIFY:
            launches.clear()
            x = torch.randn(r, n, device=dev)
            cap.on = True
            y = fn(x)
            cap.on = False
            res["compiled"].append({"n_rows": r, "n_cols": n, **describe(launches, x, y)})
        res["resources"] = [{"n_cols": c["n_cols"], "num_warps": c["num_warps"],
                             "shared_bytes": c["shared"], "ptx_lines": c["ptx"].count("\n"),
                             "branches": c["ptx"].count("bra"), "shuffles": c["ptx"].count("shfl"),
                             "barriers": c["ptx"].count("bar.sync") + c["ptx"].count("barrier.sync")}
                            for c in res["compiled"] if "ptx" in c]

        res["stage"] = "test"
        fails = []
        for r, n in TESTS:
            for scale in (1.0, 10.0, 200.0):
                torch.manual_seed(r * n)
                x = torch.randn(r, n, device=dev) * scale
                keep, want = x.clone(), torch.softmax(x, dim=1)
                y = fn(x)
                torch.cuda.synchronize()
                if y.shape != want.shape or y.dtype != want.dtype:
                    fails.append({"shape": [r, n], "error": f"output is {tuple(y.shape)} {y.dtype}"})
                elif not torch.equal(x, keep):
                    fails.append({"shape": [r, n], "error": "kernel modified its input"})
                elif not torch.allclose(y, want, rtol=1e-3, atol=1e-5):
                    bad = ~torch.isclose(y, want, rtol=1e-3, atol=1e-5)
                    i, j = bad.nonzero()[0].tolist()
                    fails.append({"shape": [r, n], "scale": scale, "bad_elements": int(bad.sum()),
                                  "first_bad": [i, j], "got": str(y[i, j].item()),
                                  "want": want[i, j].item()})
        if fails:
            res["failures"] = fails[:6]
            return
        res["stage"] = "bench"

        def timeit(f, reps=200):
            for _ in range(20):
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

        bench = []
        for r, n in BENCH:
            x = torch.randn(r, n, device=dev)
            bench.append({"shape": [r, n], "us": timeit(lambda: fn(x)),
                          "torch_us": timeit(lambda: torch.softmax(x, dim=1))})
        res["bench"] = bench
        res["latency_us"] = math.exp(sum(math.log(b["us"]) for b in bench) / len(bench))
        res["ok"] = True
    except BaseException as e:
        tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == path]
        res["error"] = {"type": type(e).__name__, "message": str(e)[:2000],
                        "line": tb[-1].lineno if tb else None, "code": tb[-1].line if tb else None}
    finally:
        with open(out_path, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
