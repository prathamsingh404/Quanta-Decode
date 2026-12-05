# Quanta-Decode

Quanta-Decode runs text generation on a Windows NVIDIA GPU using a trained target model, a trained draft model, packed NVFP4 decoder weights and speculative verification. It includes a command line, a local HTTP service and reproducible GPU and model benchmarks. The verified device is an 8 GB GeForce RTX 5050 Laptop GPU (SM120), driver 621.40. The inference engine uses Transformers and PyTorch.

The latest study found that changing four future tokens changed an earlier prediction and its cached state in all 48 tensor-wide FP4 model–question cases. Replaying the original activation scales removed the effect in all 48. In a separate serving comparison, two drafts trained against the deployed quantized target achieved 7.46–7.63 tokens/s, the original draft reached 7.69, and the same target alone reached 16.33. The evidence supports the correctness diagnostic. A serving speedup remains open. [Research report, prior art and reproduction commands](RESEARCH.md)

## Run a model

From the repository root in PowerShell, install the CUDA build of PyTorch first. The recorded environment used Python 3.13.15, PyTorch 2.13.0+cu130, CUDA 13.0 NVRTC, CUDA bindings 13.5.0, Transformers 4.57.6 and triton-windows 3.9.0.post30. CUDA headers come from the NVIDIA runtime package. The default build compiles the GEMV on first use using NVRTC. Initial model loading, weight packing, Triton compilation and shape calibration can take substantially longer than subsequent requests.

```powershell
uv venv --python 3.13 .venv
$py = ".\.venv\Scripts\python.exe"
uv pip install --python $py --index-url https://download.pytorch.org/whl/cu130 "torch==2.13.0+cu130"
uv pip install --python $py "transformers==4.57.6" "cuda-bindings==13.5.0" "nvidia-cuda-runtime==13.5.37" "triton-windows==3.9.0.post30" -e ".[audit,inference]"
$models = @("--target", "EleutherAI/gpt-neo-125m", "--target-revision", "21def0189f5705e2521767faed922f1f15e7d7db", "--draft", "roneneldan/TinyStories-1M", "--draft-revision", "77f1b168e219585646439073245fe87e56b3023e")
.\.venv\Scripts\quanta-generate.exe @models --prompt "Once upon a time" --max-new-tokens 32 --temperature 0 --output artifacts/my_generation.json
```

Model IDs download the specified revisions. Local snapshot directories are accepted in their place. The target and draft must share the token-to-ID mapping. The engine packs the target's linear projections except the output embedding head. GPT-Neo-125M has 72 such projections. The draft, embeddings, normalization and output head retain their inference precision. Per-request KV caches, rejection rollback, EOS and output budgets apply to both CLI and HTTP.

This workstation already has both snapshots. These commands use the files from the recorded test and work offline.

```powershell
$targetPath = Join-Path $env:USERPROFILE ".cache/huggingface/hub/models--EleutherAI--gpt-neo-125m/snapshots/21def0189f5705e2521767faed922f1f15e7d7db"
$draftPath = Join-Path $env:LOCALAPPDATA "quanta-decode/models/TinyStories-1M/77f1b168e219585646439073245fe87e56b3023e"
.\.venv\Scripts\quanta-generate.exe --target $targetPath --draft $draftPath --prompt "Once upon a time" --max-new-tokens 32 --temperature 0
```

```powershell
.\.venv\Scripts\quanta-serve.exe @models --port 8080
```

In another PowerShell window, send a completion request. The service binds to loopback and processes one generation at a time. The GPU verifier also supports batched tensors.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
$body = @{model="EleutherAI/gpt-neo-125m"; prompt="Once upon a time"; max_tokens=32; temperature=0.8; seed=1} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/completions -Method Post -ContentType "application/json" -Body $body
```

Use `--draft-length 0` for target-only generation. The default stochastic policy uses exact rejection sampling with a residual or bonus draw. At temperature zero the verifier checks the target's greedy choices. `--reset` enables the step-aware temperature policy. Positive `--beta` relaxes acceptance and changes the output distribution. Both are explicit options. Every run records generated token IDs, accepted counts and actual elapsed time.

Omit `--draft` to load only the target on the CLI or server. For a paired model, `--adaptive-draft` compares elapsed seconds per emitted token with drafting disabled and enabled. It probes four rounds on each route, discards the first timing on each route, and selects the lower measured cost for the rest of the request. Calibration is included in request latency. The generation JSON records both measurements and the selected width. A short completion can finish before calibration completes. This option requires exact acceptance. In HTTP use `"adaptive_draft": true`.

Use `--reset --beta 0.1 --relaxation-budget 0.05` to cap the total extra acceptance allowance for one completion at 0.05. The HTTP parameter is `relaxation_budget` and the response reports `relaxation_spent`. Zero selects exact acceptance. The mathematical bound is relative to the same quantized target with the same temperature policy. [Derivation and assumptions](AUDIT.md#request-wide-bound-on-the-effect-of-ears-relaxation)

The CLI and server accept five target precision settings.

| Precision | Projection executed |
|---|---|
| `dense` | Ordinary pretrained FP16 or BF16 linear layers. |
| `nvfp4` (default) | Packed weights and full-precision FP16/BF16 activations. Runtime calibration selects tiled CUDA-core GEMV or tensor-core weight-only matmul. |
| `native_w4a4` | Blackwell FP4 tensor-core multiplication. Every activation is dynamically quantized and its scales are swizzled on the GPU. Weights and their scales are packed once. |
| `rowwise_w4a4` | Native FP4 multiplication with a separate FP32 global activation scale for each token. GPT-Neo eager attention can group projections during verification while evaluating each attention query over its own KV prefix. Other architectures use serial verification. |
| `adaptive_fp4` | Times the entire native W4A4 projection, including activation preparation, against the W4A16 path and caches the faster route for that shape. Selecting this mode permits activation quantization to change output tokens. |

Native FP4 uses a tensor-wide activation scale. In a real GPT-Neo run, scoring a five-position block in one native call changed eight of ten top-token choices relative to scoring the identical positions individually across two prompts. The generator now prefills the full prompt and scores subsequent target positions individually for `native_w4a4` and `adaptive_fp4`. This costs throughput and preserves the one-token target arithmetic through speculative cache rollback. The report includes per-position total variation distances, original logits differences and token IDs for the corrected route. [Native FP4 comparison](artifacts/draft_routing_native_w4a4.json) · [Adaptive precision comparison](artifacts/draft_routing_adaptive_fp4.json)

In a rotating-order FP16 pilot with three real GSM8K prompts and a 48-token cap, packed fixed-width speculation, adaptive drafting and direct decoding reached 13.0, 23.2 and 27.6 tokens/s at temperature 0.8. The routes emitted 144, 109 and 144 tokens respectively because EOS can occur at different times under stochastic sampling. In the paired greedy condition each route emitted the same 144 tokens, at 13.6, 24.2 and 26.3 tokens/s respectively. These measurements support turning off an expensive draft on this model pair. [Requests, seeds and timing traces](artifacts/draft_routing_nvfp4.json)

The full Windows run also checks the ordinary Transformers generation API against the corrected native and adaptive precision decoders. Each precision matched all 48 greedy token IDs on two prompts. In the longer drafting experiment, all three routes produced identical greedy output on the tested prompts and the calibration chose direct decoding on all 12 requests. At temperature 0.8, six measured requests per route gave 10.81 tokens/s with fixed drafting, 22.41 with calibration and 26.12 with direct decoding. [Native parity](artifacts/native_w4a4_parity.json) · [Adaptive precision parity](artifacts/adaptive_fp4_parity.json) · [Repeated drafting measurements](artifacts/draft_routing.json)

## Rowwise FP4 verification

The new mode is opt-in. From the PowerShell setup above, use `quanta-generate --precision rowwise_w4a4` with the target, draft and prompt arguments. Add `--serial-verification` to measure the same quantized model with one target call per position. The HTTP server accepts `--precision rowwise_w4a4` at startup. On a serial backend, `adaptive_draft` immediately selects direct decoding because drafting cannot reduce the number of target evaluations.

Changing four future tokens while holding the first position and tensor shape fixed moved the first-token distribution by 0.302 and 0.419 total variation on two real GPT-Neo prompts with tensor-wide scaling. The same intervention gave exactly zero change on both prompts with per-token scaling. Ordinary block decoding still diverged on one of the two greedy sequences. Preserving each attention prefix and calling the original output head on one row at a time resolved that failure. [Tensor-wide intervention](artifacts/heldout_native_w4a4.json) · [Ordinary-block ablation](artifacts/rowwise_raw_block_ablation.json) · [Corrected verification](artifacts/heldout_rowwise_w4a4.json)

Across 12 boundary cases the grouped path exactly matched serial logits, all cached keys and values, and the next prediction after a partial rollback. The cases cover FP16 and BF16, prompt lengths 255 and 257 around GPT-Neo's local attention window, and proposal blocks of 4, 16 and 17. The specialized path relies on GPT-Neo eager attention in the recorded Transformers environment. [Boundary checks](artifacts/prefix_invariance.json)

In a separate timing run, the rowwise GPT-Neo target and TinyStories draft generated up to 32 tokens per prompt on three further GSM8K questions, twice per route with rotated order after warmup. The target weights, per-token activation scales, prompt, seed and draft width were identical for the fixed grouped and fixed serial routes. Those routes emitted identical token IDs at both temperatures. [Paired timings and sequences](artifacts/rowwise_serial_comparison.json)

| Temperature | Fixed serial | Fixed grouped | Adaptive | Direct target |
|---|---:|---:|---:|---:|
| Greedy | 2.78 tokens/s | 5.91 tokens/s | 12.59 tokens/s | 15.78 tokens/s |
| 0.8 | 3.65 tokens/s | 6.04 tokens/s | 16.36 tokens/s | 19.56 tokens/s |

SmolLM2-360M-Instruct assigned lower probability to the reference answers under rowwise scaling on a separate four-question check. Over 332 answer tokens, perplexity was 2.565 in dense BF16, 2.840 in tensor-wide native FP4 and 3.044 in rowwise FP4. Each comparison supplied the gold prefix and predicted one token at a time. This sample measures the effect of changing the quantized target, including its prompt prefill. It does not isolate the cause of the loss or estimate a change in free-generation math accuracy. [Held-out reference likelihoods](artifacts/rowwise_reference_likelihood.json) · [Real HTTP completion](artifacts/rowwise_http.json)

Add `--rowwise-study` to the Windows reproduction command to run the held-out route comparisons, prefix checks, HTTP completion and teacher-forced quality comparison. The original default precision is `nvfp4` (weight-only).

## Measurements

| Question | Windows result |
|---|---|
| Does the format work? | Device decoding matched the FP64 oracle's expected half bits for the finite codebook. Neighboring-scale search achieved 21.268 dB on the fixed Gaussian matrix and 21.249–21.294 dB on 12 trained GPT-Neo query projections. The brief's absmax recipe gives 20.426 dB on the same Gaussian matrix. |
| Does greedy speculation preserve the output? | All 2,560 token positions across 20 GSM8K prompts matched packed target-only generation in FP16. Three prompts also matched the independent Transformers greedy entry point on all 384 positions. The report captures a real stochastic HTTP completion. |
| Is the packed kernel faster? | At 14,336 × 4,096 and one activation row, CUDA-core W4A16 took 120.8 µs and dense FP16 took 383.5 µs. Native W4A4 took 275.0 µs with prepacked activations and 984.6 µs including dynamic packing. At four rows the respective times were 290.4, 379.7, 355.2 and 1,055.2 µs. The four-row CUDA-core kernel reached 34.4% of measured device-copy bandwidth. |
| Is generation faster? | At temperature 0.8, dense BF16 target-only generation reached 37.17 tokens/s, packed target-only reached 22.95, packed exact speculation reached 11.45, and packed coupled speculation reached 10.27. At temperature 1.0, packed exact reached 9.89 and coupled reached 9.31. The requested consistent 15% gain remains unmet. |
| Is verification faster? | At batch 8, five proposals and a vocabulary of 151,936, the complete GPU verifier took 1.127 ms versus 15.742 ms in eager PyTorch. Peak additional allocation fell 71.4%. With distribution statistics already computed, a single controller step averaged 49.9 µs through eager launches or 18.2 µs through isolated static-buffer CUDA Graph replay. The standalone generator uses eager launches. |
| Does generation solve the math questions? | GPT-Neo scored zero on the three-question, 32-token smoke test. On the first five GSM8K questions, SmolLM2-360M-Instruct with a 135M draft produced one correctly formatted and correct answer under packed exact decoding. The other four configurations scored 0/5 at the 192-token cap. This sample cannot establish accuracy preservation. |
| What is established about novelty? | Prior work describes small-M NVFP4 CUDA-core decoding, entropy-based temperature control and uncertainty-based relaxed verification. The engineering contribution here is their runnable integration, correctness checks and measured trade-offs. A quality-preserving serving advantage remains an open research question. |

The large projection uses seeded weights and real GPU execution. A second sweep uses a trained 768 × 768 projection. Timings use CUDA events and an L2 flush before each measured call. The native W4A4 comparator uses PyTorch scaled matrix multiplication and reports both prepacked and dynamic-activation timings. The default dispatcher times two weight-only paths on first use per device, dtype and shape. It preserves FP16/BF16 activations and keeps target weights packed, even during prefill. The optional older C++ extension may yield different timings. Raw measurements identify the stimulus and baseline. [Packing](artifacts/checkpoint_1_report.json) · [Large projection](artifacts/large_projection_bandwidth.json) · [Trained projection sweep](artifacts/projection_crossover.json)

The verifier microbenchmark runs real kernels on seeded logits and compares an eager implementation of the same policy. The serving benchmark measures synchronized generation on pretrained models with actual prompts. It reports warm request time including prefill, first generated block availability, generated tokens/s, acceptance and request-level decode time per token after the first block. P95 and P99 interpolate only three request observations in each condition. Those values describe this sample. [Verifier timings](artifacts/verifier_latency.json) · [Serving ablations and generated answers](artifacts/serving_ablation.json) · [Greedy and HTTP verification](artifacts/greedy_and_http.json)

The independent instruction-model reports retain prompts, completions, token IDs, budgets, parsed predictions and correct answers for the same five cases. A separate run exercises the adaptive W4A16/W4A4 choice through ordinary text generation. [Instruction-model results](artifacts/instruction_model_accuracy.json) · [Native W4A4 results](artifacts/native_instruction_accuracy.json) · [Adaptive generation](artifacts/adaptive_generation.json)

Qwen2.5-1.5B-Instruct supplied a second check with a 256-token cap. Dense and packed greedy generation both scored 0/5 under the strict format. With the 0.5B draft at temperature 0.8, exact ReSET and ReSET with a 0.05 relaxation budget produced identical token sequences on every paired question. Both scored 0/5 under the strict rule. Reading the five saved responses shows four correct final quantities expressed in ordinary prose and one incorrect profit calculation. This post-run reading explains the format sensitivity. The prespecified scores stand. [Greedy completions](artifacts/qwen_greedy_accuracy.json) · [Budgeted and exact completions](artifacts/qwen_budget_accuracy.json)

Over 2,925 answer tokens from 20 GSM8K reference solutions, perplexity increased from 2.446 in BF16 to 2.545 in W4A16 and 2.745 in native W4A4. The most probable next token agreed with BF16 on 91.86% of positions in W4A16 and 87.93% in W4A4. The scorer feeds each preceding gold token through the generation cache. This prevents a later gold token from changing an earlier activation scale. [Reference-answer probabilities](artifacts/reference_answer_likelihood.json)

## Reproduce the Windows measurements

With the environment above, run the following from the checkout. The script obtains pinned model snapshots and verifies the GSM8K test-file SHA-256. It runs the tests, format checkpoint, kernel sweeps, HTTP and greedy checks, verifier timings, serving ablations and plots. Use `--target`, `--draft` and `--dataset` to supply existing local files. Use `--output` to save an independent run.

```powershell
.\.venv\Scripts\python.exe scripts/verify_windows.py --output artifacts/reproduction
```

Add `--quality` to run the paired instruction-model answer evaluation and teacher-forced reference-answer comparison. This also downloads the pinned 360M and 135M SmolLM2 Instruct checkpoints. The accuracy test uses each model's chat template, the same five questions, seeds and 192-token budget, and a standalone numeric answer after `####`. The separate likelihood experiment scores the complete supplied worked answers to 20 questions and measures how often quantization changes the most probable next token under identical context. [Instruction target](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) · [Instruction draft](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

To reproduce all reported instruction-model comparisons, add both `--quality` and `--qwen-quality`. The latter obtains the pinned 1.5B and 0.5B Qwen2.5 Instruct checkpoints. The final summary records which numerical targets were reached and which hardware and accuracy claims remain open. [Run summary](artifacts/run_summary.json)

Each stage is independently runnable. For example, the verifier latency and regressions can be checked without downloading model weights.

The recorded test suite passed 56 tests with zero skips, including all 200 per-position entropy estimates compared with scalar history, exact-mode distribution checks, packed activation byte checks, shape dispatch and CUDA Graph replay. The built wheel was installed separately and its packaged kernel ran against the numerical oracle. [Regression report](artifacts/unit_tests.xml)

```powershell
.\.venv\Scripts\python.exe -m pytest -q -ra
.\.venv\Scripts\python.exe -m benchmarks.bench_verifier --output artifacts/verifier_latency.json
.\.venv\Scripts\python.exe -m benchmarks.plot_quanta_results
```

![Measured projection latency by row count](artifacts/plots/gemv_crossover.png)

![Throughput and draft acceptance by temperature](artifacts/plots/speculative_throughput.png)

[Accuracy and latency plot](artifacts/plots/reasoning_accuracy_latency.png) · [Effective bandwidth plot](artifacts/plots/effective_bandwidth.png)

## Packing API

```python
from quanta_decode.quant import quantize_to_nvfp4, ref_nvfp4_linear

# weight is [N, K], with K divisible by 16. x has last dimension K.
w, block, scale = quantize_to_nvfp4(weight, scale_policy="min_error_neighbors")
expected = ref_nvfp4_linear(x, w, block, scale)
```

Weights occupy nine bytes per 16-element block plus one FP32 scalar per matrix. Even-indexed weights use the low nibble. The low-level packer's default is the prescribed absmax policy. The model converter explicitly chooses the lower-error neighboring-scale policy. This changes the offline quantizer while preserving the byte format.

## Limitations and prior work

The Windows evidence covers one consumer GPU and single-request generation. Production vLLM/CUTLASS integration, continuous batching, distributed tensor parallelism, physical pre-Blackwell hardware, B200/RTX 5090 performance and full reasoning-suite accuracy remain unverified. GPU performance counters denied access and Compute Sanitizer could not initialize the WDDM debugger. The bandwidth plot uses bytes per operation divided by time and a measured device-copy reference. A hardware-counter roofline and warp-stall breakdown require those profiling permissions. [Nsight log](artifacts/gemv_ncu.txt) · [Sanitizer log](artifacts/gemv_memcheck.txt)

The initial audit screened 381 bibliographic records and examined the closest primary papers in detail. It documents the mathematical limits of relaxed sampling and the invalid benchmark evidence removed from the original repository. [Prior-art audit](AUDIT.md) · [Literature index](artifacts/literature_screen.jsonl) · [ReSET](https://arxiv.org/abs/2606.13233) · [EARS](https://arxiv.org/abs/2512.13194)
