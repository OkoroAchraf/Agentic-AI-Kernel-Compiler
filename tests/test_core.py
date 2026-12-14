import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import pytest
from agentic_compiler import agent, gates, ptx, volta

PTX = """.version 7.0
.target sm_75
.address_size 64
.visible .entry k(
\t.param .u64 .ptr .global .align 1 k_param_0,
\t.param .u64 k_param_1,
\t.param .u32 k_param_2
)
{
\t@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];
\tex2.approx.f32 %r33, %r32;
\t.loc 1 2 3
\tret;
}
\t.section .debug_abbrev
"""


def test_adapt():
    s = ptx.adapt_for_volta(PTX)
    assert "ex2" not in s and ".loc" not in s and ".section" not in s
    assert s.index(".extern .func") < s.index(".entry") and "[param1+0], %r32" in s and "ld.global.b32 %r1," in s
    assert ptx.entry_params(PTX) == ("k", ["u64", "u64", "u32"])


def test_shared_cta_stripped():
    s = ptx.adapt_for_volta(PTX.replace("\tret;", "\tst.shared::cta.b32 [ %r3 + 0 ], %r4;\n\tret;"))
    assert "st.shared.b32 [ %r3 + 0 ], %r4;" in s


def test_extract_joins_split_reply():
    reply = ("```python\nimport triton\n@triton.jit\ndef k(x):\n    pass\n```\ntext\n"
             "```python\ndef softmax(x):\n    return x\n```")
    src = agent.extract(reply)
    assert "@triton.jit" in src and "def softmax(" in src


def test_alias_renamed_launcher():
    src = "import triton\n@triton.jit\ndef k(x):\n    pass\n\ndef triton_softmax(x):\n    return x\n"
    out, name = agent.add_alias(src)
    assert name == "triton_softmax" and gates.static_check(out) is None
    assert agent.add_alias(out) == (out, None)                              # already has softmax
    two = src + "\ndef softmax_fast(x):\n    return x\n"
    assert agent.add_alias(two) == (two, None)                              # ambiguous: leave it


def test_suite_files_exist():
    from agentic_compiler import suite
    for name in suite.SUITE:
        assert suite.path(name).exists(), name


def test_predicated_ex2_is_not_silently_accepted():
    with pytest.raises(ptx.PtxError):
        ptx.adapt_for_volta(PTX.replace("\tex2", "\t@%p1 ex2"))


@pytest.mark.parametrize("rc,out,want", [
    (0, "VC check\nEQUIVALENT", "proved"),
    (1, "NOT EQUIVALENT: 2 mismatched element(s)\n  y[0]", "rejected"),
    (1, "error: optimized kernel: data race on Shared", "rejected"),
    (1, "error: optimized kernel: Unsupported instruction", "unsupported"),
    (1, "error: reference kernel: uninitialized", "error"),
    (0, "", "unsupported")])
def test_classify(rc, out, want):
    assert volta.classify(rc, out)["verdict"] == want


def test_static():
    for f in Path(__file__).parent.parent.glob("kernels/**/*.py"):
        assert gates.static_check(f.read_text()) is None
    assert "not allowed" in gates.static_check("import os")


def test_params_match_triton_abi():
    a = [{"kind": "ptr", "value": "x"}, {"kind": "ptr", "value": "y"},
         {"kind": "int", "value": 1}, {"kind": "int", "value": 64}]
    # Shape seen on Colab T4: M=1 folded away, two hidden pointers appended.
    assert ptx.volta_params(a, ["u64", "u64", "u32", "u64", "u64"]) == [
        "ptr:x", "ptr:y", "int:64", "ptr:scratch", "ptr:scratch"]
    with pytest.raises(ptx.PtxError):
        ptx.volta_params(a, ["u64", "u64", "u32", "u32", "u32", "u64"])
    # Seen in the experiment: Triton kept stride 1 as a parameter.
    s = [{"kind": "ptr", "value": "x"}, {"kind": "ptr", "value": "y"}, {"kind": "int", "value": 16},
         {"kind": "int", "value": 1}, {"kind": "int", "value": 16}, {"kind": "int", "value": 1}]
    assert ptx.volta_params(s, ["u64"] * 8) == [
        "ptr:x", "ptr:y", "int:16", "int:1", "int:16", "int:1", "ptr:scratch", "ptr:scratch"]
    # Folding reported by the worker is authoritative.
    k = [dict(a, known=True) for a in a if a["kind"] == "int"]
    assert ptx.volta_params(a[:2] + k[1:], ["u64", "u64", "u32"]) == ["ptr:x", "ptr:y", "int:64"]


def res(v, us):
    return {"ok": True, "stage": "bench", "tests_pass": True, "latency_us": us, "volta": {"verdict": v}}


def test_loop_keeps_best_verified_and_hides_volta(tmp_path):
    for mode, best in (("full", 2), ("compiler", 1)):
        rs, seen = iter([res("proved", 9.), res("rejected", 1.), res("proved", 5.)]), []
        s = agent.run(mode, 3, tmp_path / mode, chat=lambda m: seen.append(m) or "```python\nx=1\n```",
                      evaluate=lambda src: next(rs))
        assert s["best"]["iter"] == best
        assert any('"volta"' in m[-1]["content"] for m in seen) == (mode == "full")


@pytest.mark.skipif(not os.environ.get("VOLTA_BIN"), reason="needs VOLTA_BIN")
def test_volta_proves_reference_against_itself():
    src = ptx.reference_softmax(1, 5, ["u64", "u64", "u32"], 0, 1)
    src = src.replace(")\n{\n", ")\n.reqntid 1\n{\n", 1)
    r = volta.check({"ptx": src, "n_rows": 2, "n_cols": 5, "grid": [2], "num_warps": 1, "shared": 0,
                     "args": [{"kind": "ptr", "value": "x"}, {"kind": "ptr", "value": "y"},
                              {"kind": "int", "value": 5}]})
    assert r["verdict"] == "proved", r


@pytest.mark.skipif(not os.environ.get("VOLTA_BIN"), reason="needs VOLTA_BIN")
@pytest.mark.parametrize("name,want", [("masked_neg_inf", "proved"),     # -inf padding as raw bits
                                       ("masked_zero_bug", "rejected")])  # padding 0.0 is a real bug
def test_masked_padding(name, want):
    src = (Path(__file__).parent / "ptx" / f"{name}.ptx").read_text()
    r = volta.check({"ptx": src, "n_rows": 1, "n_cols": 1, "grid": [1], "num_warps": 1, "shared": 0,
                     "args": [{"kind": "ptr", "value": "x"}, {"kind": "ptr", "value": "y"},
                              {"kind": "int", "value": 7}]})
    assert r["verdict"] == want, r
