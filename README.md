# Agentic AI Kernel Compiler

An LLM agent writes Triton softmax kernels and
revises them using compiler feedback. Correctness goes through two gates:
tests against PyTorch, and **Volta**, a formal equivalence checker that proves a
kernel's PTX computes softmax for every input (over the reals, at a given width).

## Running it (Google Colab, T4 GPU)

1. Open `colab.ipynb` in Colab, set **Runtime → T4 GPU**.
2. Add the secret `ILLINOIS_CHAT_KEY` (Colab Secrets). If the key belongs to your
   own Illinois Chat bot, set `os.environ['ILLINOIS_CHAT_COURSE'] = '<bot name>'`.
3. Zip `agentic_compiler kernels tests scripts patches` as `project.zip`, upload it
   to `/content`, and run the cells in order:

| Cell | Does | Time |
|---|---|---|
| 1 | Unzip, check GPU | seconds |
| 2 | Build Volta with our patch | ~3 min |
| 3 | Tests + the gates on the sample kernels (no LLM) | ~2 min |
| 4 | Seeded-kernel suite: tests vs Volta (no LLM) | ~10 min |
| 5 | One agent run | ~15 min |
| 6 | Full experiment (4 modes × 3 repeats) | 2–4 h |

Then: `python -m agentic_compiler.analyze runs/exp2` prints the results tables.

Repair experiment (research question 2): the agent starts from each seeded bug that
passes the tests, in `compiler` mode (Volta hidden) and `full` mode (Volta shown).
Resumable; rerun the same command after a disconnect.

    python -m agentic_compiler.agent repair --out runs/repair
    python -m agentic_compiler.analyze runs/repair

Shape experiment: each mode's fastest shipped kernel and the baseline vs
`torch.softmax` on 15 shapes (table + bandwidth plot in `runs/shapes/`).

    python -m agentic_compiler.shapes --runs runs/exp2 runs/repair

## Layout

| Path | Contents |
|---|---|
| `agentic_compiler/agent.py` | Agent loop, prompts, the 4 modes, CLI (`eval`, `agent`, `experiment`, `rescore`) |
| `agentic_compiler/gates.py` | Static check, runs the worker, feedback per mode |
| `agentic_compiler/worker.py` | Subprocess: load, capture launch + PTX, tests, benchmark |
| `agentic_compiler/volta.py`, `ptx.py` | Volta gate: PTX adaptation, softmax reference PTX, verdicts |
| `agentic_compiler/llm.py` | Illinois Chat client (`gpt-oss:120b`) |
| `agentic_compiler/analyze.py` | Results tables |
| `patches/volta-triton.patch` | Our changes to Volta (pinned commit `c091559`) |
| `kernels/baseline.py`, `kernels/suite/` | Baseline, 4 correct variants and 10 seeded bugs |
| `agentic_compiler/suite.py` | Runs the suite: which bugs tests catch, which only Volta catches |
| `FinalProj.ipynb` | William's original agent prototype |

Modes: `oneshot` (one try), `iterative` (pass/fail + runtime only), `compiler`
(structured compiler/test/resource feedback, Volta hidden), `full` (compiler
feedback + Volta; only proved kernels accepted). Volta runs on every
test-passing kernel in every mode so all modes can be scored by it.

## Making Volta work on Triton PTX

| Problem | Fix | Where |
|---|---|---|
| `tl.exp` lowers to `ex2.approx`, unsupported | Rewritten to Volta's `__symexpf` hook (same on both sides) | `ptx.py` |
| `{ %r1 }` loads, `st.shared::cta` | Rewritten to accepted forms | `ptx.py` |
| Hidden Triton params, folded `1` args | Matched from the captured launch | `ptx.py`, `worker.py` |
| `-inf` padding stored as raw bits `0xFF800000` | Integer constants read by float ops are reinterpreted as float bits | patch |
| `exp(-inf)` not simplified | `exp(-inf)=0`, `±inf ± finite = ±inf` | patch |
| All lanes store the same reduction result (flagged as race) | Write-write allowed only if values are provably equal | patch |

The patched Volta passes its own test suite (262 tests) and the paper's
benchmarks, including all 12 racy kernels.

## Results (T4, `gpt-oss:120b`; 4-mode experiment: 6 attempts, 3 runs per mode)

| Mode | Success | Best µs (median / best) | Best kernel Volta-proved |
|---|---|---|---|
| oneshot | 2/3 | 109.6 / 106.1 | 2/2 |
| iterative | 3/3 | 80.9 / 80.8 | 3/3 |
| compiler | 3/3 | 89.0 / 73.8 | 2/3 |
| full | 3/3 | 91.8 / 88.8 | 3/3 |

Hand-written baseline: 66 µs. Volta on the 39 test-passing agent kernels:
34 proved, 5 rejected, 0 undecided.

- **Seeded bugs:** `bug_epsilon` and `bug_clamp` pass the tests; Volta rejects both.
- **Agent kernels:** the 5 rejections are data races on a read-back of the output.
  All 5 use the same pattern as the suite's `ok_readback`: store exp(x - max) to y,
  load it back, store the normalized value. Inspected in detail (`compiler_1/cand_03`):
  a false alarm, since the racing read comes from a duplicate lane whose store is predicated off. Volta's race check
  is stricter than needed here; it cost compiler mode its fastest kernel.
- **Seeded-kernel suite (15 kernels):** of 10 bugs, tests catch 5 and only Volta
  catches 5. Run on every kernel (`--volta-all`), Volta rejects 8 of 10; it *proves*
  `bug_no_max` (overflow does not exist over the reals) and cannot handle
  `bug_fp16_sum`. Tests and Volta are complementary. 1 false alarm on 5 correct
  kernels (`ok_readback`).
- **Repair experiment (start from a test-passing bug, 15 runs per mode):**

  | Mode | Shipped correct | Shipped buggy/unverified | Attempts to first proved | Median shipped µs |
  |---|---|---|---|---|
  | compiler (Volta hidden) | 13/15 | 2 | 1.4 | 99.4 |
  | full (Volta shown) | 15/15 | 0 | 1.5 | 76.2 |

  Volta does not speed up repair (the agent rewrites rather than patches), but in
  `full` mode it blocked 10 wrong test-passing kernels and nothing buggy shipped.
- **Shape experiment (15 shapes vs `torch.softmax`):** the baseline matches or beats
  PyTorch (1.02–1.32×) from N=512 up. Agent kernels written from scratch are tuned
  to the benchmark shapes and fall to 0.45–0.8× on wide rows; `full`'s proved kernel
  is slowest, because compiler mode's faster kernel was blocked by the read-back
  false alarm. Starting from a good kernel (repair runs), `full` keeps baseline
  speed. All Triton kernels pay ~30 µs launch overhead on small inputs.
- **Limits:** proofs cover widths 16 and 37 only, floats modeled as reals,
  3 runs per mode.

## AI assistance

Parts of this codebase were developed with the assistance of Claude Code. All AI
assisted code was thoroughly reviewed and tested alongside its development. All
tests were run by us.

## Done / left

Done
- [x] Agent generate–revise loop (William's prototype, extended)
- [x] Compile, PTX extraction, resource feedback
- [x] Tests vs PyTorch, benchmarking, best-kernel tracking
- [x] Volta gate working on Triton PTX (patch + adapters)
- [x] 4-mode experiment run and analyzed
- [x] Seeded-kernel suite, including `--volta-all`
- [x] Repair experiment (`agent repair`)
- [x] Shape experiments (`agentic_compiler.shapes`)
- [x] All 5 rejected agent kernels inspected: same read-back pattern
- [x] Final report 

Left
- [ ] Optional: more runs per mode, larger attempt budget
