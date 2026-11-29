"""PTX adaptation for Volta, and the independent softmax specification."""
from __future__ import annotations
import re

# f32 bits of log2(e): Triton lowers exp(x) to ex2.approx(x * LOG2E).
LOG2E_F32 = "0f3FB8AA3B"
SYMEXP_DECL = (".extern .func (.param .b32 func_retval0) __symexpf\n"
               "(\n\t.param .b32 __symexpf_param_0\n)\n;\n")
_EX2 = re.compile(r"^(\s*)ex2\.approx(?:\.ftz)?\.f32\s+(%\w+)\s*,\s*([^;\s]+)\s*;", re.M)


class PtxError(Exception):
    pass


def symexp_call(dst: str, src: str, i: int) -> str:
    return (f"\t{{\n\t.param .b32 param{i};\n\tst.param.f32 [param{i}+0], {src};\n"
            f"\t.param .b32 retval{i};\n\tcall.uni (retval{i}),\n\t__symexpf,\n"
            f"\t(\n\tparam{i}\n\t);\n\tld.param.f32 {dst}, [retval{i}+0];\n\t}}\n")


def adapt_for_volta(ptx: str) -> str:
    """Replace ex2 by Volta's uninterpreted exponential hook.

    Both sides get the same substitution 2^y -> e^y. Softmax uses only exp laws
    that hold for every base, so a proof transfers; f32 approximation error is
    outside Volta's real-number model either way.
    """
    body = re.split(r"^\s*\.section\s", ptx, maxsplit=1, flags=re.M)[0]  # DWARF tail
    body = re.sub(r"^\s*\.(loc|file)\s.*$", "", body, flags=re.M)
    # `.shared::cta` is the default shared window for a non-cluster launch; Volta
    # only parses plain `.shared`.
    body = re.sub(r"\.shared::cta\b", ".shared", body)
    # LLVM NVPTX prints one-register loads as "{ %r1 }"; Volta rejects that form.
    body = re.sub(r"\{\s*(%[a-z]+\d+)\s*\}", r"\1", body)
    n = 0

    def sub(m):
        nonlocal n
        n += 1
        return symexp_call(m[2], m[3], n)
    body = _EX2.sub(sub, body)
    if re.search(r"\bex2\.", body):
        raise PtxError("exp lowered to a predicated or non-f32 ex2, which the Volta adapter cannot model")
    if n and "__symexpf_param_0" not in body[:body.find(".entry")]:
        body = re.sub(r"^(\s*\.address_size\s+64\s*)$", lambda m: m[1] + "\n" + SYMEXP_DECL,
                      body, count=1, flags=re.M)
    return body


def entry_params(ptx: str) -> tuple[str, list[str]]:
    """Kernel name and the PTX type of each parameter."""
    m = re.search(r"\.entry\s+([\w$]+)\s*\((.*?)\)\s*[^;{]*\{", ptx, re.S)
    if not m:
        raise PtxError("no kernel .entry found in PTX")
    return m[1], re.findall(r"\.param\s+\.(\w+)", m[2])


def block_size(ptx: str, default: int) -> int:
    m = re.search(r"\.reqntid\s+(\d+)", ptx)
    return int(m[1]) if m else default


def volta_params(args: list[dict], types: list[str]) -> list[str]:
    """Match captured launch arguments to PTX params.

    Triton may fold integer arguments equal to 1 into the code (version and
    call dependent) and may append two hidden u64 pointers, which are bound to
    a declared scratch array. When the worker could not read Triton's folding
    decision, try keeping all 1s, then dropping all of them.
    """
    unknown = [a for a in args if a["kind"] == "int" and a["value"] == 1 and not a.get("known")]
    options = [args] + ([[a for a in args if not any(a is u for u in unknown)]] if unknown else [])
    for opt in options:
        vals = [f"{a['kind']}:{a['value']}" for a in opt]
        hidden = types[len(vals):]
        if len(types) >= len(vals) and hidden in ([], ["u64", "u64"]):
            return vals + ["ptr:scratch"] * len(hidden)
    raise PtxError(f"cannot match launch arguments {[a['kind'] + ':' + str(a['value']) for a in args]} to PTX params {types}")


def reference_softmax(rows: int, n: int, types: list[str], x: int, y: int) -> str:
    """Single-thread PTX: y[r,i] = exp(x[r,i]) / sum_j exp(x[r,j]) for r < rows.

    Derived from the definition, not from any Triton kernel. `types` mirrors the
    candidate's params because `volta compare` shares one --param list; `x` and `y`
    are the positions of the input and output pointers.
    """
    total = rows * n
    decl = ",\n".join(f"\t.param .{t} softmax_ref_param_{i}" for i, t in enumerate(types))
    o = [".version 7.0\n.target sm_75\n.address_size 64\n" + SYMEXP_DECL,
         f".visible .entry softmax_ref(\n{decl}\n)\n{{",
         f"\t.reg .f32 %f<{3 * total + 2}>;\n\t.reg .b64 %rd<5>;",
         f"\tld.param.u64 %rd1, [softmax_ref_param_{x}];",
         f"\tld.param.u64 %rd2, [softmax_ref_param_{y}];",
         "\tcvta.to.global.u64 %rd3, %rd1;\n\tcvta.to.global.u64 %rd4, %rd2;"]
    for r in range(rows):
        o.append("\tmov.f32 %f0, 0f00000000;")
        for k in range(r * n, (r + 1) * n):
            a, e = 1 + k, 1 + total + k
            o += [f"\tld.global.f32 %f{a}, [%rd3+{4*k}];",
                  f"\tmul.f32 %f{a}, %f{a}, {LOG2E_F32};",
                  symexp_call(f"%f{e}", f"%f{a}", k + 1).rstrip(),
                  f"\tadd.f32 %f0, %f0, %f{e};"]
        for k in range(r * n, (r + 1) * n):
            q = 1 + 2 * total + k
            o += [f"\tdiv.rn.f32 %f{q}, %f{1 + total + k}, %f0;",
                  f"\tst.global.f32 [%rd4+{4*k}], %f{q};"]
    return "\n".join(o + ["\tret;\n}\n"])
