# Quanta-Decode research evaluation

**December 5, 2026. Windows, one GeForce RTX 5050 Laptop GPU, batch one.** Quanta-Decode produces real completions and exposes a reproducible failure mode in block verification. The tested drafts make generation substantially slower. The strongest research direction is evaluating whether a quantized verifier preserves the conditional distribution of a serial decoder. The original high-temperature serving and reasoning-quality objectives remain open.

![First-token distribution changes by question and paired serving throughput ratios](artifacts/plots/fp4_verification_study.png)

Left, each point changes only the four later tokens in one five-token block. Right, horizontal intervals resample complete prompts within the serving study.

## What executes

| Stage | Input, operation and output | Evidence and scope |
|---|---|---|
| Model loading and packing | A tokenizer maps prompt text to IDs. Transformers loads pretrained weights. The packer encodes 16 weights per block with E2M1 payload, E4M3 local scales and one FP32 global weight scale. Output embeddings remain in inference precision. | [Model loader](src/quanta_decode/generate.py), [packer](src/quanta_decode/quant/pack_nvfp4.py), [independent reconstruction](src/quanta_decode/quant/dequant_ref.py) |
| Projection | Weight-only mode chooses between small-M CUDA-core GEMV and packed matmul. Native W4A4 also packs activations and invokes scaled matrix multiplication. Tensor-wide and per-token activation scales define different models. | [CUDA entry point](src/quanta_decode/ops/gemv_cuda.py), [native W4A4](src/quanta_decode/ops/native_fp4.py), [trained and controlled kernel timings](artifacts/projection_crossover.json) |
| Generation | Native FP4 prefills the full prompt. The optional draft proposes a suffix. The target scores it. The verifier commits the accepted prefix plus a replacement or bonus, stops at EOS and crops both caches as needed. The exact stochastic route uses zero relaxation. | [Generation loop](src/quanta_decode/generate.py), [GPU sampler](src/quanta_decode/speculative/coupled.py), [HTTP and stock Transformers checks](artifacts/distilled_http_parity.json) |
| Grouped verification | On supported eager GPT-Neo models, rowwise FP4 batches compatible projections. Each attention query sees its physical prefix. The output head scores each row separately. The implementation now packs the shared Q/K/V input once and appends each tile of keys and values once per layer. | [Implementation](src/quanta_decode/ops/gpt_neo_verify.py), [logit, cache and rollback checks](artifacts/shared_qkv_prefix_check.json) |
| Reporting | The engine returns actual token IDs, EOS or length termination, proposed and accepted counts, and synchronized wall time. Benchmarks join these observations with source rows, seeds and model revisions. The local HTTP service serves one generation at a time. | [Serving](src/quanta_decode/serve.py), [paired requests](artifacts/distilled_objective_comparison.json) |
| Experimental helpers and external systems | The separate EARS adapter accepts tensors supplied by its caller. The scalar boundary controller and the Triton serving policy have different implementations. There is no verified live vLLM or SGLang integration. The PyTorch fake operator supplies shape metadata during tracing. Real CUDA dispatch runs during generation. | [Adapter](src/quanta_decode/speculative/vllm_adapter.py), [operator registration](src/quanta_decode/ops/gemv_cuda.py), [hardware and integration scope](AUDIT.md) |

## Experiment 1. Can future tokens change the past?

For each of GSM8K test rows 160–183, prefill the actual question up to its last five tokens. Hold the first token of that five-token block fixed. Replace the four later tokens with the first four tokens of the next real question. Keep shape, initial KV cache, weights, dtype and device fixed. Observe the first output logit vector and the first newly written KV entry in every layer. Rerun the original suffix as a reproducibility control. This is a diagnostic intervention on ordinary block execution. Production tensor-wide decoding already uses serial verification.

| Model | Activation precision | Earlier logits changed | Earlier cached state changed | Top token changed | Median TV | Maximum TV |
|---|---|---:|---:|---:|---:|---:|
| GPT-Neo-125M | Dense FP16 | 0/24 | 0/24 | 0/24 | 0 | 0 |
| GPT-Neo-125M | Tensor-wide FP4 | 24/24 | 24/24 | 9/24 | 0.311 | 0.632 |
| GPT-Neo-125M | Per-token FP4 | 0/24 | 0/24 | 0/24 | 0 | 0 |
| SmolLM2-360M-Instruct | Dense FP16 | 0/24 | 0/24 | 0/24 | 0 | 0 |
| SmolLM2-360M-Instruct | Tensor-wide FP4 | 24/24 | 24/24 | 3/24 | 0.120 | 0.272 |
| SmolLM2-360M-Instruct | Per-token FP4 | 0/24 | 0/24 | 0/24 | 0 | 0 |

TV is half the sum of absolute differences between the two first-position softmax distributions at temperature one. Every identical-suffix control passed. All 24 questions were shared across models, so these are 24 paired questions and 48 model–question conditions. The intervention frequency on ordinary drafting traffic is unknown. [Inputs, individual predictions and per-layer cache-change counts](artifacts/future_token_intervention.json)

The implementation explains why a causal mask is insufficient. For activation matrix X, tensor-wide scaling takes g = max(abs(X))/(448 × 6), with special handling for zero and underflow. A later row can change g. That changes the rounded local block scale used for the earlier row, which can change its projected activations before the attention mask is applied. Rowwise scaling removes that cross-row dependency. Different matrix shapes and attention reductions can still change numerical results. Two independent questions at full-prompt decode boundaries also exhibited first-position TV of 0.269 and 0.272 under tensor-wide scaling, and exactly zero under rowwise scaling. [Tensor-wide decode](artifacts/full_prefill_native_w4a4.json), [rowwise decode](artifacts/full_prefill_rowwise_w4a4.json)

**Scale intervention.** We repeated the 24 questions per model, recording the actual global scale of every native projection during the original forward pass, 72 scales for GPT-Neo and 224 for SmolLM2. We then held only these global scales fixed, recomputed all local block scales and matrix products from the modified input, and rescored it. Replaying the original suffix first reproduced the unmodified logits and KV values exactly. Substituting the alternative suffix under fixed global scales changed zero earlier logits and zero earlier KV entries in all 48 cases. This control preserves the native matrix-multiply path and isolates the role of the dynamic global scales in the observed effect. The recorded values depend on the original suffix and serve only as an experimental intervention. [Paired scale-replay data](artifacts/future_token_scale_replay.json)

## Experiment 2. Does reducing verifier work improve serving?

Sharing the input pack removes two of three Q/K/V packing operations in each grouped projection. Appending a tile of keys and values together reduces cache concatenations. Each query still reads a contiguous copy of its own prefix when required. Against the independent serial model, all 12 combinations of dtype, tile boundary and local-attention boundary matched exactly for logits, cached keys and values, and the next logits after partial rollback. Tested widths were 4, 16 and 17. Tested prefill lengths were 255 and 257. [Parity runs](artifacts/shared_qkv_prefix_check.json)

On four additional questions, width four, 16-token cap and one measured repeat after warmup, fixed speculation changed from 8.35 to 8.04 tokens/s at temperature zero, and from 7.23 to 7.73 at 0.8. Direct stochastic decoding also moved from 15.31 to 16.44 between sessions. Every paired token sequence matched across the two builds in these runs. These timings establish no isolated serving improvement. The two code changes were tested together. Their individual latency contributions remain unresolved. [Before](artifacts/verifier_before.json), [after](artifacts/verifier_after.json)

## Experiment 3. Can targeted training rescue speculation?

We trained two actual TinyStories-1M drafts on serial predictions of the deployed GPT-Neo rowwise FP4 teacher. We sampled 64 distinct official GSM8K training questions and reserved 16 more training questions for validation. The 80 selected question strings have zero exact matches in the official test file. No gold answer was supplied. The teacher sampled at temperature 0.8 with EOS stopping. There were 931 training positions and 240 validation positions. Both fits started from the same pretrained weights, saw the same contexts and used two epochs of AdamW at 0.00025. Each optimizer update used one question's mean position loss. The student trained in FP32 and was saved and evaluated in FP16. The teacher used full-prompt prefill and one-token cached decoding. Student validation scores used a full causal pass over the same histories. Consequently validation overlap is a diagnostic, and the actual generation experiment decides serving performance.

| Draft | Held-out mean KL, nats | Held-out probability overlap | Held-out greedy agreement |
|---|---:|---:|---:|
| Pretrained | 7.202 | 18.56% | 16.25% |
| Forward-KL training | 4.235 | 19.13% | 11.25% |
| Total-variation training | 6.459 | 17.76% | 9.17% |

At any fixed history with target probabilities p and draft probabilities q, the exact acceptance probability is the sum over tokens of q times min(1,p/q), with zero-q tokens contributing zero. This equals the sum of min(p,q), or one minus TV. After rejection the sampler uses the normalized positive part of p−q. Adding accepted and replacement mass recovers p when both scores refer to the same causal history. Positive relaxation changes this identity. Neither mean KL nor greedy agreement determines multi-position throughput. For example, the paired prompt-bootstrap interval for the KL model's overlap change spans −2.67 to +3.30 percentage points. [KL fit](artifacts/draft_distillation.json), [TV fit](artifacts/draft_distillation_tv.json)

The head-to-head serving test used official test rows 128–139, 24 generated tokens maximum, two seeds per prompt, temperature 0.8, exact sampling and width four. A separate prompt warmed each route. Route order rotated. Each throughput is total emitted tokens divided by total generation seconds, including prefill and ending at synchronized device completion. Loading, packing models and CPU tokenization precede this timer. Intervals use 2,000 paired bootstrap draws of entire prompts, retaining seeds and routes. They describe variability over this sample and exclude between-device and between-session variability.

| Route | Tokens/s | Ratio to rowwise direct, 95% interval | Accepted / proposed | Emitted tokens / rounds |
|---|---:|---:|---:|---:|
| Dense FP16 direct | 42.22 | 2.58 [2.45, 2.72] | — | 576 / 576 |
| Rowwise FP4 direct | 16.33 | 1.00 | — | 562 / 562 |
| Original draft | 7.69 | 0.47 [0.45, 0.50] | 105 / 1,587 | 546 / 441 |
| KL-trained draft | 7.63 | 0.47 [0.43, 0.50] | 99 / 1,525 | 524 / 427 |
| TV-trained draft | 7.46 | 0.46 [0.42, 0.49] | 103 / 1,595 | 553 / 450 |

The KL/base throughput ratio was 0.993 [0.942, 1.049]. The TV/base ratio was 0.970 [0.908, 1.037]. EOS and independent speculative draws explain why emitted lengths can differ across exact stochastic routes. The dense model also has different weights and activations in numerical terms. A separate 12-question study at rows 96–107 gave 7.06 tokens/s for KL, 7.26 for the original draft, 16.05 for rowwise direct and 40.15 for dense direct. On three greedy prompts the original draft, trained draft and quantized direct route agreed. A separate HTTP run with the trained checkpoint matched stock Transformers on all 48 greedy token positions. These comparisons measure serving speed and parity. GSM8K math accuracy was not scored in this experiment. [Five-route comparison](artifacts/distilled_objective_comparison.json), [first study](artifacts/distilled_serving.json), [greedy](artifacts/distilled_greedy.json), [HTTP](artifacts/distilled_http_parity.json)

## Experiment 4. How much improvement is required?

Generate a real target continuation for each of six other questions, then time the target and draft on those same token histories. For width k, measure k single-row draft forwards, one grouped target verification of k+1 positions and k+1 ordinary target forwards. Each condition has a warmup and five timed repeats in rotated order. The grouped logits must match the serial logits exactly. Let D be milliseconds for the k draft forwards, V for the grouped target block and C for one direct target position. The break-even emitted tokens per round is (D+V)/C. Multiplying by 1.15 gives the threshold for a 15% advantage over direct under this cost model.

| Proposal width | Median required tokens per round to break even | Maximum possible | Ideal full-acceptance speed ratio |
|---|---:|---:|---:|
| 1 | 1.33 | 2 | 1.51 |
| 2 | 1.87 | 3 | 1.61 |
| 4 | 2.73 | 5 | 1.83 |
| 8 | 4.49 | 9 | 2.01 |

Width four delivered only 1.23–1.24 emitted tokens per round in the serving test. It would require about 3.14 to clear the 15% direct-decoder target under the measured component costs. These are conditional estimates for different prompts from the serving study. The replay excludes sampling, rollback, controller work, prefill and draft catch-up. Its ideal full-acceptance column is an arithmetic estimate, never an observed speedup. The original brief also requires comparing the coupled sampler to exact speculation. That separate comparison still misses its 15% target at both tested temperatures. [Recorded forward timings and exact traces](artifacts/speculation_cost.json), [original acceptance criteria](artifacts/run_summary.json)

## Experiment 5. Can calibration recover quantized-model quality?

We estimated one global activation scale per projection on the first 32 official GSM8K **training** questions, using SmolLM2-360M-Instruct and its normal chat prompt. For each of the 224 projections we took the median of the observed prompt-wide global scales. Only training-question activations entered scale selection. The frozen values were reused for every evaluation answer. Every test route used full-prompt prefill followed by cached, single-token teacher forcing over test rows 200–207. No prompt string occurred in both partitions. Every output comparison covers the same 1,103 answer positions. The fixed-scale arm recomputes the local FP4 scales from the actual activations at each forward pass. [Calibration implementation](benchmarks/bench_calibrated_fp4.py), [per-layer scales, hashes and per-question outcomes](artifacts/calibrated_fp4_quality.json)

| SmolLM2 condition | Perplexity, lower is better | Reference top-1 | Mean excess NLL over dense, nats per token, paired 95% interval |
|---|---:|---:|---:|
| Dense BF16 | 2.267 | 81.50% | Reference |
| Dynamic tensor-wide FP4 | 2.488 | 77.97% | 0.093 [0.061, 0.127] |
| Per-token FP4 | 2.459 | 78.51% | 0.081 [0.037, 0.125] |
| Train-calibrated fixed FP4 | 2.565 | 77.24% | 0.124 [0.063, 0.183] |

This calibration recipe failed to recover dense likelihood. Its observed loss exceeded per-token scaling by 0.042 nats/token, with a question-bootstrap interval of [−0.019, 0.100]. The sample cannot establish which FP4 recipe wins in general. The ordering of dynamic tensor-wide and per-token scaling reversed relative to the earlier four-question pilot. Quantization quality therefore remains a separate problem from eliminating future-token dependence. No throughput or free-generation accuracy claim follows from this teacher-forced comparison.

## Prior art and novelty

The existing screen contains 381 bibliographic records with keyword tags. That count describes discovery. For this investigation we examined selected primary-source passages in DistillSpec, ReSET and Li, and the abstracts or documentation listed below. We searched English and Chinese terms for speculative verification, batch invariance, future-token effects and quantization. There was no exhaustive CNKI, Wanfang, paywalled full-text or patent-claim review. The dates, full author lists and identifiers are in the linked primary records. Published speedups use different hardware, baselines and workloads. [Discovery records](artifacts/literature_screen.jsonl), [earlier subsystem review](AUDIT.md)

| Work and material examined | Finding relevant to Quanta-Decode | Consequence |
|---|---|---|
| Leviathan, Kalman and Matias, ICML 2023, proceedings abstract | Exact speculative sampling with a cheaper proposal model. Reports 2–3× acceleration for T5-XXL relative to the authors' T5X baseline. | Exact acceptance and residual sampling are established. [Paper](https://proceedings.mlr.press/v202/leviathan23a.html) |
| Zhou et al., DistillSpec, 2023/24, method and appendix selections | Studies draft alignment, the data-generating policy and divergences including TV. Reports 10–45% speedups over conventional speculation in its tested settings. | Our KL/TV study applies prior methods to a specific quantized teacher. Our target-generated short trajectories differ from their recommended draft-on-policy recipe. [Paper](https://arxiv.org/html/2310.08461v2) |
| Lee et al., ReSET, 2026, selected implementation and performance sections | Microscaled low-M decoding and step-aware temperature control already appear together. | Direct precedent for two central claims. [Paper](https://arxiv.org/html/2606.13233v1) |
| Sun et al., EARS, 2025, abstract | Relaxes verification according to target uncertainty and reports an accuracy/throughput trade-off. | Relaxed acceptance has prior art and changes the output law. [Paper](https://arxiv.org/abs/2512.13194) |
| Retsinas et al., EMNLP 2026, proceedings abstract | Shows how activation quantizers using statistics across sequence positions break autoregressive causality, and how training can exploit this dependency. | Direct precedent for the causal mechanism. Our intervention measures deployed NVFP4 projection effects on speculative scores and cached state. [Paper and DOI](https://aclanthology.org/2026.emnlp-main.2432/) |
| Patel, Jain and Bhalla, November 2026, abstract and authors' technical note | Demonstrates future-token leakage in MXFP8 attention for released models and introduces a causal kernel. Reports a reduction in full-sequence versus prefix top-token disagreement from 0.416% to 0.021% on a 32K Qwen3-4B-Base experiment. | Direct precedent for model-level diagnosis and token-local scaling. Their attention-value quantization, model, context and denominator differ from our projection experiment. [Paper](https://arxiv.org/abs/2611.36044), [authors' examples](https://www.sarvam.ai/blogs/causal-mxfp8-attention) |
| Velikonivtsev, Koltakov and Kuznedelev, FLAMIA, November 2026, abstract | Implements microscaling attention on Blackwell with safeguards against scale-induced causal leakage, including a mixed NVFP4/FP8 training path. | Credible prior art extends to Blackwell and FP4. A first-discovery claim about low-precision causality would be untenable. [Paper](https://arxiv.org/abs/2611.03344) |
| Li, 2026, fixed-reference design and limitations | Retains parallel quantized projections across physical attention-view boundaries, restores each query's view, and validates commit state on specific consumer stacks. | Closest architectural precedent. A general claim to inventing prefix-preserving grouping would be untenable. [Paper](https://arxiv.org/html/2610.03228v1) |
| Gond et al., LLM-42, 2026, abstract | Uses a fixed verification schedule and rollback for deterministic inference. | Reference-based verification also predates this study. [Paper](https://arxiv.org/abs/2601.17768) |
| NVIDIA cuDNN and FlashInfer, API documentation | Specify batch-invariant quantization or per-row scale support for low-precision operations. | Per-token scaling is an available baseline. We have no side-by-side vendor throughput result here. [cuDNN](https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize), [FlashInfer](https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_fp4.html) |
| Li et al., EAGLE-3, 2025, abstract. Hu et al., SAM Decoding, ACL 2025, proceedings record and abstract | Target-feature prediction and suffix-automaton retrieval provide stronger or cheaper proposal sources. | A comparison limited to TinyStories cannot establish superiority over practical drafting systems. [EAGLE-3](https://arxiv.org/abs/2503.01840), [SAM Decoding](https://aclanthology.org/2025.acl-long.595/) |
| QSpec, EMNLP 2025, proceedings abstract | Reuses weights and KV across complementary low- and high-precision stages. Reports up to 1.64× over its high-precision baseline. | Close competitor for combining speculative decoding with quantization on constrained hardware. [Paper](https://aclanthology.org/2025.emnlp-main.240/) |
| Sadhukhan et al., MagicDec, 2024, abstract. Huang et al., SpecDec++, 2024, abstract | Context and batch alter the KV bottleneck. Adaptive candidate length has a decision-theoretic treatment. | Width selection and hardware-aware break-even analysis are established directions. [MagicDec](https://arxiv.org/abs/2408.11049), [SpecDec++](https://arxiv.org/abs/2405.19715) |
| Cook et al., Four Over Six, 2025, abstract. Cim et al., 2026, abstract | Study adaptive NVFP4 block scaling and layer/block FP4 sensitivity. | Quality must be evaluated against calibrated alternatives before attributing a general advantage to a scale rule. [Four Over Six](https://arxiv.org/abs/2512.02010), [layerwise diagnostic study](https://arxiv.org/abs/2603.08747) |

**Novelty verdict.** Problem and theory have strong prior art. The sampling algorithm, per-token scale and projection grouping also have close precedents. The application to two small pretrained models on one consumer GPU yields concrete empirical evidence and a useful diagnostic. Integration and measurement are the strongest contributions. End-to-end performance superiority and broad reasoning-quality preservation failed their current evidentiary tests. The existing four-question SmolLM2 likelihood comparison worsened from perplexity 2.565 in dense BF16 to 2.840 in native FP4 and 3.044 in rowwise FP4. A change that restores causality can still lower model quality. [Held-out reference likelihood](artifacts/rowwise_reference_likelihood.json)

## Verification record and open defects

The original benchmark suite reports a 13.97× verifier microbenchmark speedup and 71.36% lower scratch allocation against its eager implementation on seeded logits. The M=4 projection reached 34.35% of measured copy bandwidth against a 70% objective. On real serving prompts the coupled sampler was 10.33% slower than exact speculation at temperature 0.8 and 5.88% slower at temperature 1. These historical results concern three different baselines. None can substitute for the five-route end-to-end test above. [Original criteria and raw comparisons](artifacts/run_summary.json)

| Finding | Change or disposition | Evidence |
|---|---|---|
| High scientific impact. The previous native block diagnostic prefills all but the final prompt token. Production native generation prefills the whole prompt. | Updated the diagnostic to prefill the entire prompt and intervene after the first generated input. The historical diagnostic remains informative about its own boundary. | [Corrected comparison](benchmarks/bench_draft_routing.py), [new raw run](artifacts/full_prefill_native_w4a4.json) |
| Reporting ambiguity. The summary's format PASS did not identify which scaling algorithm cleared the target. | Added the policy and original absmax result. The original Gaussian requirement failed at 20.426 dB. Neighbor-scale search passed at 21.268 dB. | [Summary](artifacts/run_summary.json), [checkpoint evidence](artifacts/checkpoint_1_report.json) |
| The standalone scalar controller interpreted an explicitly empty string-boundary list as a request to install default boundaries. | Preserve the empty list and test ID-only boundary configuration. Cleaned up docstrings that implied production vLLM integration or proven drift prevention. | [Controller](src/quanta_decode/controllers/reset_drift_controller.py), [regression](tests/test_reset_controller.py) |
| Kernel diagnostics remain incomplete on Windows. | The stored Nsight Compute run lacks performance-counter access. Compute Sanitizer failed to initialize the WDDM debugger. The optional extension and server GPU stacks have separate verification requirements. | [Nsight log](artifacts/gemv_ncu.txt), [sanitizer log](artifacts/gemv_memcheck.txt) |

We inventoried tracked source, tests, configs, build files and experiments, parsed the tracked Python and JSON, checked dependency compatibility and ran the installed GPU tests. Manual inspection prioritized generation, cache, native FP4, sampling, training, scoring and benchmark provenance. This was not an independent line-by-line proof of every CUDA instruction or a clean-room replication. The pinned Windows setup was reused. Test coverage by line, long-duration serving behavior, multi-device correctness, other driver versions, and comparable vLLM/SGLang measurements remain unverified. Greedy agreement in the dense and W4A16 modes cannot certify bit-identical serial distributions on every stochastic prefix. [Test results](artifacts/research_tests.xml), [build and core pipeline](README.md)

The source locations for the changed behaviors are the activation-scale calculation and prepacked rowwise product, grouped scoring, full-prefill diagnostic, summary criterion and standalone delimiter configuration. [Scale computation](https://github.com/prathamsingh404/Quanta-Decode/blob/5bf670a/src/quanta_decode/ops/native_fp4.py#L58), [grouped scoring](https://github.com/prathamsingh404/Quanta-Decode/blob/5bf670a/src/quanta_decode/ops/gpt_neo_verify.py#L27), [diagnostic](https://github.com/prathamsingh404/Quanta-Decode/blob/490b6eb/benchmarks/bench_draft_routing.py#L16), [summary](https://github.com/prathamsingh404/Quanta-Decode/blob/490b6eb/benchmarks/summarize_run.py#L35), [controller](https://github.com/prathamsingh404/Quanta-Decode/blob/b5ef74c/src/quanta_decode/controllers/reset_drift_controller.py#L41)

The final GPU regression suite passed all 58 tests. The package build produced a wheel with both runtime CUDA headers and a source archive containing the benchmarks and tests. We installed the wheel into a separate directory, started Python outside the checkout, checked its import location and generated eight actual tokens with all 72 GPT-Neo projections packed. This reused the installed dependencies and cached model weights. It verifies wheel contents and runtime dispatch on this workstation. [Installed-wheel output and digest](artifacts/installed_wheel_generation.json), [test XML](artifacts/research_tests.xml)

## Decision plan

1. **First, qualify the causal diagnostic on an independent implementation.** Freeze the checker and thresholds. Compare dynamic tensor-wide, per-token, and a static scale calibrated only from training data. Use identical suffix interventions at two lengths and two widths. Include dense, identical-suffix, first-KV and post-rollback controls. The directional prediction is that changing future tokens affects earlier results only when an operation couples their numerics. Any failure of a repeat control invalidates that run. Reproduce on another backend and architecture before claiming scope beyond this implementation. This has the strongest local evidence and the highest plausible experimental contribution.
2. **Separate quantization quality from causality.** On a train split select any calibrated scale recipe, then freeze it. On independent instruction prompts measure full-answer teacher-forced loss, free-generation exact match and format failures against dense and W4A16. Bootstrap whole questions. Require causal controls to pass and report the paired quality interval against a predeclared acceptable loss. This is feasible locally, with strong prior art and moderate potential for a useful engineering result.
3. **Use the measured break-even condition to select a draft.** Start with widths one and two, a matched-domain drafter or a target-feature head, and an inexpensive retrieval baseline on a workload that actually repeats text. Train on draft-generated prefixes as a separate ablation. Measure emitted tokens per round, synchronized tokens/s and first-token latency jointly. Freeze the choice on development data and require the lower bound of a paired throughput interval to exceed 1.15 versus the same direct target for a claimed 15% deployment win. Compare separately to the original exact-speculation baseline. Retire any combination that misses break-even. The present evidence argues against investing further in tuning the same width-four tiny draft alone.
4. **Qualify external serving claims after a local win.** Use the same target, precision, sampling policy, offered load, prompt distribution and EOS handling across backends. Include actual activation preparation in timing. Test concurrency, long contexts and tail latency on a supported serving stack. B200/SM100, physical pre-Blackwell hardware, locked-clock cross-device comparisons and an independent replication remain open. The Windows-only requirement applies to the work reported here.

## Reproduce the new experiments

Use the Windows environment and pinned target/draft snapshots from the README. The commands below use the same model revisions and source files. Use new checkpoint directories for a new training run. A reproduction can compare emitted IDs, distributions and weight hashes separately from timing, which is sensitive to GPU clocks and other work.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:TRITON_DEFAULT_FP_FUSION = "1"
$data = Join-Path $env:LOCALAPPDATA "quanta-decode/datasets"
$models = Join-Path $env:LOCALAPPDATA "quanta-decode/models"
$target = Join-Path $env:USERPROFILE ".cache/huggingface/hub/models--EleutherAI--gpt-neo-125m/snapshots/21def0189f5705e2521767faed922f1f15e7d7db"
$base = Join-Path $models "TinyStories-1M/77f1b168e219585646439073245fe87e56b3023e"
$smol = Join-Path $models "SmolLM2-360M-Instruct/a10cc1512eabd3dde888204e902eca88bddb4951"
$test = Join-Path $data "gsm8k-test.jsonl"
$train = Join-Path $data "gsm8k-train.jsonl"
$repo = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data"
New-Item -ItemType Directory -Force $data | Out-Null
curl.exe -fL "$repo/train.jsonl" -o $train
curl.exe -fL "$repo/test.jsonl" -o $test
Get-FileHash $train,$test
$kl = Join-Path $models "TinyStories-gptneo-rowwise-kl-reproduction"
$tv = Join-Path $models "TinyStories-gptneo-rowwise-tv-reproduction"
$out = "artifacts/reproduction"
& $py -m benchmarks.distill_draft --target $target --draft $base --train-data $train --checkpoint $kl --report "$out/kl.json"
& $py -m benchmarks.distill_draft --target $target --draft $base --train-data $train --objective total_variation --checkpoint $tv --report "$out/tv.json"
& $py -m benchmarks.bench_distilled_draft --target $target --draft $base --trained $kl --dataset $test --output "$out/first_serving.json"
& $py -m benchmarks.bench_distilled_draft --target $target --draft $base --trained $kl --alternative $tv --dataset $test --offset 128 --output "$out/serving.json"
& $py -m benchmarks.bench_speculation_cost --target $target --draft $kl --dataset $test --output "$out/cost.json"
& $py -m benchmarks.bench_future_tokens --targets $target $smol --dataset $test --output "$out/interventions.json"
& $py -m benchmarks.bench_calibrated_fp4 --target $smol --train-data $train --test-data $test --output "$out/calibrated_quality.json"
& $py -m benchmarks.bench_prefix_invariance --target $target --dataset $test --output "$out/prefix.json"
& $py scripts/verify_generation.py --target $target --draft $kl --dataset $test --precision rowwise_w4a4 --prompts 3 --stock-prompts 3 --tokens 16 --output "$out/http.json"
& $py -m pytest -q
```

The train SHA-256 is `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`. The test SHA-256 is `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`. Trained weights are stored as ordinary local Transformers checkpoints. Each training report records the output weight digest, source row indices and teacher-generated token IDs. The original before/after verifier comparison uses base commit `0f8c028` and the revised verifier respectively, with `benchmarks.bench_draft_routing --offset 64 --limit 4 --tokens 16 --width 4 --repeat 1 --temperatures 0 0.8 --precision rowwise_w4a4`. [Pinned GSM8K source](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c), [GPT-Neo](https://huggingface.co/EleutherAI/gpt-neo-125m), [TinyStories](https://huggingface.co/roneneldan/TinyStories-1M), [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
