# Task Tracker — Quantization and Serving Assignment

Tracks progress through `hw_l6_quant_serving.ipynb`, plus any issues hit
along the way and how they were fixed. Update this file as work happens —
check off tasks, and log issues under the relevant question as they occur.

## Q1 — Quantization from first principles (CPU, anywhere)

- [x] Part 1a — implement `quantize_dequantize`
- [x] Part 1b — implement `quantization_error`
- [x] Self-check passes (`All checks passed`)
- [x] Official run: accuracy-vs-bits sweep + 7B weight-memory table
- [x] Writeup cell answered

## Q2 — Serve BF16 vs on-the-fly 8-bit with vLLM + guidellm (H100 or L40S)

- [x] Pick a model (ungated, dense instruct, ~3B–8B params) — `Qwen/Qwen2.5-7B-Instruct`
- [x] Smoke-test the model with `vllm serve` before the full run
- [x] Part 2a — implement `vllm_launch_args`
- [x] Part 2b — implement `guidellm_command`
- [x] Part 2c — implement `extract_metrics`
- [x] Self-check passes (uses bundled sample report, runs anywhere)
- [x] Official run on GPU: BF16 vs FP8, artifacts saved to `results/q2/`
- [x] Analysis cell reloads saved reports correctly
- [x] Writeup cell answered, grounded in measured numbers

## Submission

- [x] Notebook executed top-to-bottom on GPU, all outputs visible
- [x] `results/q1/` artifacts present (plots, JSON)
- [x] `results/q2/` artifacts present (plots, JSON, guidellm `.json`/`.html`)

## Measured results (H100, Qwen/Qwen2.5-7B-Instruct)

- Weight memory: BF16 14.29 GiB → FP8 8.20 GiB (1.74x smaller; not full 2x since embeddings/LM head/norms stay BF16)
- Peak throughput (saturated, max_concurrency=64): 5830 → 8034 tok/s (1.38x)
- TTFT median: 21.5ms → 25.4ms (1.18x, FP8 slightly *slower* at the median/p90; p99 improves to 0.91x)
- ITL median: 6.04ms → 4.19ms (0.69x, FP8 31% faster — decode is memory-bound)
- requests/s: 23.5 → 32.0 (1.36x)

## Progress Log

| Date | Update |
|------|--------|
| 2026-07-25 | Repo created and pushed to GitHub. Notebook not yet started (no cells executed). |
| 2026-07-25 | H100 VM provisioned on Nebius (89.169.103.111), environment set up (venv, vLLM 0.25.1, guidellm 0.7.1, torch 2.11.0+cu130 confirmed against the H100). |
| 2026-07-25 | Implemented all five functions (1a/1b/2a/2b/2c) and picked `Qwen/Qwen2.5-7B-Instruct` as the Q2 model. Verified Q1 locally, then ran the full notebook on the VM. Both self-checks and the official Q2 GPU run passed; writeup filled in with the real measured numbers above. |

## Issues & Fixes

| Date | Issue | Fix |
|------|-------|-----|
| 2026-07-25 | `vllm serve` crashed during `torch.compile`/Triton kernel build with `Python.h: No such file or directory`. The VM's base image doesn't ship Python dev headers, which Triton's JIT-compiled CUDA kernels need. | `sudo apt-get install -y python3-dev` on the VM. |
| 2026-07-25 | After fixing the header issue, `vllm serve` still failed with `FileNotFoundError: ninja`. `ninja` was installed by pip into `.venv/bin/`, but we'd been launching `vllm`/`guidellm` via the absolute path `.venv/bin/vllm` rather than an activated venv, so `.venv/bin` was never on `PATH` for the subprocesses vLLM itself shells out to. | Always `source .venv/bin/activate` before running `vllm serve`, `jupyter nbconvert`, or anything the notebook shells out to, so `PATH` propagates to nested subprocesses. |
| 2026-07-25 | The Q2 harness's `weights_gib_from_log` (🔒 DO NOT EDIT cell) reports `nan` for weight memory in the official-run summary and `comparison.json`. Its regex expects a log line like `"weight(s) took X GiB"`, but this vLLM version (0.25.1) logs `"Model loading took X GiB and Y seconds"` instead — a version-drift mismatch, not a bug in the implemented functions. | Left the harness untouched (per DO NOT EDIT). Pulled the real GiB figures directly from `results/q2/vllm_bf16.log` / `vllm_fp8.log` and used them in the Q2.1 writeup instead (BF16 14.29 GiB vs FP8 8.20 GiB). |
| 2026-07-25 | Guidellm 0.7.1's CLI is spec-based (`--flag kind=...,key=value`), undocumented in the notebook beyond pointers to `--help`. Needed exact flag/field names (`--backend kind=openai_http,target=...,model=...`, `--data kind=synthetic_text,prompt_tokens=...,output_tokens=...`, `--profile kind=synchronous\|throughput,max_concurrency=...`, `--constraint kind=max_duration,seconds=...`, `--output kind=json\|html,path=...`). | Read the installed guidellm source directly on the VM (`backends/openai/http.py`, `data/deserializers/synthetic.py`, `benchmark/profiles/*.py`, `scheduler/constraints/request.py`) to confirm field names before implementing `guidellm_command`. |

## Notes

- `.gitignore` currently excludes `results/`. If you want the Q1/Q2 artifacts (plots, JSON, guidellm `.json`/`.html`) committed for submission, that entry needs to be removed or the files force-added — flag this before pushing.
- Model choice `Qwen/Qwen2.5-7B-Instruct` was smoke-tested and used for the official run; it's an ungated, dense 7B instruct model well within vLLM's on-the-fly FP8 support.
