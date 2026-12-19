# Ascend DeepSeek-V4.1 Low-Latency TP8 Production Delivery Architecture RFC & `.whl` API Contract

- **Document Status**: Authoritative Baseline (Phase 0.1 Sign-Off)
- **Author / Chief Architect & Mentor**: 暹罗猫·总控 / Neon总控 (`@gemini-lead`, Gemini 4 Neon High)
- **Reference Champion Baseline (READ-ONLY)**: `D:/RSI/dsv41-low-latency/r18_stage` @ `ba7e58d` (`freeze-950dt-58wins-m6-lossless`, `3,474.9 µs` / `85 kernels` / 100% bit-exact, diff vs `fdc6fdf`)
- **Deliverable #1 (Standalone Kernel Wheel)**: `D:/RSI/ascend-dsv41-kernels` (distribution: `ascend-dsv41-kernels`, import: `dsv41_kernels`)
- **Deliverable #2 (Clean `vllm-ascend` Delivery Branch)**: `D:/RSI/vllm-ascend-delivery` @ `feat/dsv41-low-latency-delivery` (branched from upstream `origin/main` `96e218c`)
- **Execution Engineers**: **Astra (GPT)** (`.whl` foundation + `comm/engram/spec_decode` + PR 1/2/3) & **Sol (GPT)** (`.whl` `attention/moe/fused_layer` + PR 4/5)

---

## 1. Executive Summary & Architectural Non-Negotiables (P0 Iron Laws)

The 58-Win campaign (`fdc6fdf..ba7e58d`) proved that pure `M=6`, 100% lossless TP8 decode on Ascend 950DT reaches **`3,474.9 µs/step`** (`85` kernels). Rapid race iteration accumulated ~25k LOC across 91 files, 60+ fragmented `VLLM_ASCEND_RSI_*` env vars, superseded R0-R23 dead kernels, cross-layer piercing (`dsa_v41.py` invoking MoE via `mhc_bundle`), embedded DSL/Triton kernels scattered across `models/` / `worker/` / `quantization/`, and 3-layer nested `.read_text().replace(...)` source patching (`_rsi_opt71_consumer_4in1.py` -> `_rsi_opt59.py` -> `_rsi_neon_attn_push_mhc.py` / `_rsi_r21_mega.py` / `_rsi_qsmla_n8_dsl.py` / `mixed_quant_attention.py`).

This RFC establishes the production architecture to refactor `ba7e58d` into **two clean, upstream-mergeable, zero-regression engineering exemplars**:

1. **`ascend-dsv41-kernels` (`dsv41_kernels`)**: A standalone, versioned, ABI-checked kernel package (analogous to `deep-build`) owning **100% of Ascend 950DT CANNbotDSL & Triton decode kernels**, runtime scratch/window lifecycle, and native `@dsl.jit` mega-kernel composition.
2. **`vllm-ascend` (`feat/dsv41-low-latency-delivery` off `96e218c`)**: A clean 5-PR integration using a single structured `--additional-config` entry point, clean `DeepSeekV41DecoderLayer` strategy delegation, and isolated `vllm_ascend/patch/` hooks for the 2 upstream `vllm` OPT-41B touchpoints.

### P0 Architectural Iron Laws (Veto-Enforced)

| # | Iron Law | Automated Verification |
|---|---|---|
| **L1** | **Zero reverse dependency in `.whl`**: `dsv41_kernels` MUST NEVER import `vllm` or `vllm_ascend` (including `vllm_ascend.envs`, `vllm.triton_utils`, `vllm.logger`). Allowed runtime dependencies: `torch`, `torch_npu`, `triton`, `cannbotdsl`, Python stdlib. | `ast` import-graph gate in CI (`tests/test_import_isolation.py`) |
| **L2** | **Zero `os.environ` in hot paths & `.whl`**: No `VLLM_ASCEND_RSI_*` reads inside `dsv41_kernels` kernels or compilers. Every behavior knob is an explicit typed parameter or frozen dataclass field. | Static gate rejecting `os.environ` / `os.getenv` in `dsv41_kernels/` |
| **L3** | **Zero source-string patching**: `.read_text().replace(...)`, `tempfile` module synthesis, and AST rewriting (`_rsi_opt59.py`, `_rsi_opt71_consumer_4in1.py`) are **permanently banned**. All multi-stage fusion uses native `@dsl.jit` composition. | Static gate rejecting `read_text`, `exec_module`, `TemporaryDirectory` in `dsv41_kernels/` |
| **L4** | **Zero cross-layer piercing**: `vllm_ascend/attention/dsa_v41.py` MUST NEVER import MoE, `prepare_neon_n1_head`, or accept `n1_bundle` / `w4b_mhc_inputs`. Cross-submodule fusion is owned by `DeepSeekV41DecoderLayer` via `FusedDecodeLayerStrategy`. | `ast` import gate on `vllm_ascend/attention/` |
| **L5** | **Zero RSI scaffolding**: No `hotswap/`, no `dsv41_worker_ext.py`, no `_rsi_*` module names, no `VLLM_ASCEND_RSI_*` env vars in delivery code. | Filename & regex lint gate |
| **L6** | **Strict Bit-Exact & Latency Parity**: 5-seed 4-Case 100% lossless parity vs `ba7e58d`, kernel count <= `85`, 8-card step time <= `3,480 µs` (run once end-to-end after all 5 PRs land, then close any microsecond gap vs archived `ba7e58d` Rank-0 trace). | Final 8-card E2E acceptance gate |

---

## 2. Complete Dead-Code Purge & Embedded-Kernel Extraction Audit

Based on full static & call-graph audit of `git diff fdc6fdf..ba7e58d` in `D:/RSI/dsv41-low-latency/r18_stage` (91 changed files: 39 added in `ops/`, 16 modified in `ops/`, 28 modified/added across other `vllm_ascend/` dirs, 7 UTs, 1 doc).

### 2.1 Audit of All 39 Added Files in `r18_stage/vllm_ascend/ops/`

| # | Legacy File (`vllm_ascend/ops/...`) | Lines | Verdict | Target Destination / Action | Rationale (58-Win Champion Status) |
|---|---|---:|---|---|---|
| 1 | `_rsi_attn_push.py` | 328 | **DELETE (DEAD)** | Remove completely | R5-R8 pre-Neon Attn+Push prototype; 100% superseded by W4A (`fused_layer.w4a`). |
| 2 | `_rsi_c2_decode.py` | 587 | **KEEP -> `.whl`** | `dsv41_kernels.attention.c2_compress` | Live C2 single-request compression & 6-row projection fallback for FullMLA layers. |
| 3 | `_rsi_fused_swa_qrope_dsl.py` | 646 | **PRUNE & EXTRACT** | `dsv41_kernels.attention.swa_kv` | Keep ONLY live `rsi_fused_swa_kv_write` (D0/standalone SWA) & `try_ctx3_write` (Win #45 `m10-write`). Delete dead R6b `rsi_fast_q_rope`. |
| 4 | `_rsi_neon_attn_push.py` | 720 | **DELETE (PRUNE 25L)** | Delete kernel; move `W4AScratch` (25L) to `dsv41_kernels._internal.scratch` | W1/W2 standalone Attn+Push (no mHC) is 100% superseded by W4A; only scratch helper was still imported. |
| 5 | `_rsi_neon_attn_push_mhc.py` | 2,826 | **REFACTOR -> `.whl`** | `dsv41_kernels.fused_layer.w4a` + `compose` | Core W4A + Push-32 + MegaMHC + N1-Head (`V5` + `PLINEAR` + `FRONT_PREFETCH` + `SH_EARLY`). Strip dead V1/V2/V3/V4/non-PLINEAR/LL-unsafe branches (~1,100L removed). |
| 6 | `_rsi_neon_dspark_markov.py` | 909 | **DELETE (PRUNE 15L)** | Delete kernel; move eligibility check to `dsv41_kernels.spec_decode.markov` | R15/R16 legacy Markov chain; 100% superseded by `_rsi_tp8_markov.py` (Win #47-#50 OPT-65A/B). |
| 7 | `_rsi_neon_hc_pre_norm.py` | 1,246 | **KEEP -> `.whl`** | `dsv41_kernels.fused_layer.hc_pre_norm` | Live OPT-54 `try_initial_hc` (embed+HC+pre-norm+quant) & `compile_gate_hc` (Win #42 M9 tail collapse). |
| 8 | `_rsi_neon_mhc.py` | 606 | **KEEP -> `.whl`** | `dsv41_kernels.fused_layer.mhc` | Live standalone MegaMHC (`run_neon_mhc_into`, `GEMM_SF_COL_STRIDE`) for non-fused entry/tail/fallback. |
| 9 | `_rsi_neon_mix_dedup.py` | 635 | **DELETE (DEAD)** | Remove completely | R12-R20 FP8 routed MoE dedup; 100% superseded by MXFP4 MoE (`_rsi_neon_moe_fp4.py`). |
| 10 | `_rsi_neon_moe_fp4.py` | 1,751 | **REFACTOR -> `.whl`** | `dsv41_kernels.moe.fp4_moe` | Live MXFP4 4-slice MoE (`UP` + `SwiGLU` + `DOWN` + `P-Ramp` + `DN_PRAMP` + `MIDU_BAL` + `TSPLIT` + `wave0_push`). Export clean `@dsl.jit` `fp4_moe_stage(...)`. |
| 11 | `_rsi_neon_moe_push_mhc.py` | 1,847 | **REFACTOR -> `.whl`** | `dsv41_kernels.fused_layer.w4b` | Live W4B Push-40 (`R19` + `aiv 40` single-control-worker barrier, `w4b_zb_ll=False` champion default + MegaMHC). Strip dead non-FP4 / Push-60 / V1-V3 / dedup-FP8 / rejected `W4B_V6=1+R37` (`+35.9 us` reg) paths (~1,000L removed). |
| 12 | `_rsi_neon_qkv_prelude.py` | 1,084 | **KEEP -> `.whl`** | `dsv41_kernels.attention.qkv_prelude` | Live TP8 QKV prelude (`get_neon_qkv_prelude_kernel`) for standalone QKV + R21 projection weights/packing. |
| 13 | `_rsi_opt59.py` | 260 | **DELETE (REWRITE)** | Replaced by native `@dsl.jit` `dsv41_kernels.fused_layer.compose` | Source-string `.read_text().replace(...)` hack eliminated completely (see Section 3.3). |
| 14 | `_rsi_opt66b_greedy.py` | 107 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.lmhead_greedy` | Live Win #52 OPT-66B BF16 LMHead + Idle-AIV Greedy local-winner fusion. |
| 15 | `_rsi_opt68_l20_source.py` | 171 | **KEEP -> `.whl`** | `dsv41_kernels.attention.source_cache` | Live Win #53 OPT-68/69 L20 short SOURCE + `_publish_full_index` fusion. |
| 16 | `_rsi_opt70_context.py` | 470 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.draft_context` | Live Win #55 OPT-70 fused Draft `fc + AllGather + m10_context` with WKV prefetch. |
| 17 | `_rsi_opt71_consumer_4in1.py` | 224 | **DELETE (REWRITE)** | Replaced by native `@dsl.jit` `dsv41_kernels.fused_layer.compose` | 3-layer `.read_text()` + `ast.parse` hack eliminated completely (see Section 3.3). |
| 18 | `_rsi_pure_tp8_moe_dsl.py` | 627 | **DELETE (DEAD)** | Remove completely | R7-R8 early Pure-TP8 MoE DSL prototype; 100% superseded by `_rsi_neon_moe_fp4.py`. |
| 19 | `_rsi_qb_rope.py` | 134 | **KEEP -> `.whl`** | `dsv41_kernels.attention.qkv_prelude` | Live MXFP8 Q-B + partial RoPE for L0 / non-R21 standalone attention layers. |
| 20 | `_rsi_qnorm.py` | 105 | **KEEP -> `.whl`** | `dsv41_kernels.attention.qkv_prelude` | Live `qnorm_mx6` MXFP8 Q-norm for L0 / standalone QKV layers. |
| 21 | `_rsi_qsmla_n8_dsl.py` | 3,052 | **REFACTOR -> `.whl`** | `dsv41_kernels.attention.qsmla_n8_dsl` | Live native CANNbotDSL N8 MLA/SWA (`compact32` / `swa32`, Ring-4, UB cache). Expose clean `@dsl.jit` `mla_decode_stage(...)` (removing `_ADDR_VEC_OVERRIDE` global mutation). |
| 22 | `_rsi_r18_lmhead.py` | 221 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.lmhead` | Live R18 fused TP8 LMHead (`BF16` + `MXFP8` draft LMHead + UbMem AG + OPT-66B greedy). |
| 23 | `_rsi_r21_mega.py` | 653 | **REFACTOR -> `.whl`** | `dsv41_kernels.attention.r21_projection` | Live R21B QKV+RoPE+KV-write projection. Expose clean `@dsl.jit` `r21_projection_stage(...)` directly callable by `compose.py`. |
| 24 | `_rsi_source_cache.py` | 698 | **KEEP -> `.whl`** | `dsv41_kernels.attention.source_cache` | Live 6-row TP8 indexed source projection, C2 compression & A5 cache publication. |
| 25 | `_rsi_tp8_markov.py` | 876 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.markov` | Live Win #47-#50 OPT-65A/B TP8 DSpark Markov chain (`try_chain`, `_opt65_swa_plan5`). |
| 26 | `_rsi_tp8_mix.py` | 1,241 | **PRUNE & EXTRACT** | `dsv41_kernels.moe.fp4_primitives` | Extract ONLY live FP4 shared primitives (`DownProjection`, `gate_topk_fast`, `activate`, shape constants). Delete ~750L dead FP8 `TP8MixKernel` / `TP8GatedMixKernel`. |
| 27 | `_rsi_tp8_verify.py` | 540 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.verify` | Live Win #51 OPT-65C TP8 verify/sample host orchestration & OPT-41B post-stage adapter. |
| 28 | `_rsi_tp8_verify_fused.py` | 1,217 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.verify_dsl` | Live fused CANNbotDSL TP8 verify + greedy/stochastic (`temp=1.0`) sampler. |
| 29 | `_rsi_ubmem_allreduce_dsl.py` | 784 | **KEEP -> `.whl`** | `dsv41_kernels.comm.ubmem_dsl` | Live UbMem TP8 AllReduce, AllGather, Large-2D-AG, ZB-AG DSL kernels & window layout constants. |
| 30 | `rsi_pure_tp8_moe.py` | 484 | **DELETE (DEAD)** | Remove completely | R7-R8 prototype wrapper around `_rsi_pure_tp8_moe_dsl.py`; 100% dead. |
| 31 | `rsi_qsmla_n8.py` | 1,113 | **REFACTOR -> `.whl`** | `dsv41_kernels.attention.qsmla_n8` | Live AICPU metadata planner (`build_qsmla_n8_metadata`), workspace allocator, and standalone MLA dispatcher. Remove `opt59_epilogue` callback piercing. |
| 32 | `rsi_tp8_mix.py` | 1,207 | **SPLIT** | Weight packing & FP4 runner -> `dsv41_kernels.moe.tp8_fp4_runner`; vLLM adapter -> `vllm_ascend/models/deepseek_v41/tp8_moe.py` | Strip dead non-FP4 / dedup-FP8 paths (~500L) and cleanly separate kernel runner (`.whl`) from vLLM layer binding. |
| 33 | `rsi_ubmem_allreduce.py` | 821 | **SPLIT** | Window/transport/runtime -> `dsv41_kernels.comm.ubmem_runtime`; vLLM group glue -> `vllm_ascend/distributed/ubmem_comm.py` | Remove `FUSE_NEON_ATTN` / `FUSE_NEON_ATTN_MHC` compilation coupling from communicator `__init__`. |
| 34 | `triton/rsi_decode_plan.py` | 105 | **KEEP -> `.whl`** | `dsv41_kernels.attention.decode_plan` | Live B=1 decode QLI/SWA plan Triton kernel. |
| 35 | `triton/rsi_dspark_glue.py` | 654 | **KEEP -> `.whl`** | `dsv41_kernels.spec_decode.dspark_glue` | Live R17A short-decode glue Triton kernels (positions, slot mappings, token staging). |
| 36 | `triton/rsi_opt41_attn_meta.py` | 542 | **KEEP -> `.whl`** | `dsv41_kernels.attention.opt41_meta` | Live OPT-41B fused target attention metadata + Engram history Triton publisher. |
| 37 | `triton/rsi_qli_plan.py` | 145 | **KEEP -> `.whl`** | `dsv41_kernels.attention.decode_plan` | Live B=1, T<=6 QLI 32-Cube MXFP4 plan Triton kernel. |
| 38 | `triton/rsi_qsli_decode.py` | 168 | **KEEP -> `.whl`** | `dsv41_kernels.attention.qsli_decode` | Live 6-row QSLI decode schedule Triton kernel for `mixed_quant_attention`. |
| 39 | `triton/rsi_rope_rows.py` | 40 | **KEEP -> `.whl`** | `dsv41_kernels.attention.rope_rows` | Live 2-pair RoPE row gather Triton kernel into graph buffers. |

**Purge Summary (39 added `ops/` files)**: **6 dead files deleted outright** + **2 source-patching files eliminated via native `@dsl.jit` rewrite** + **~2,800 lines of dead V1-V4 / FP8-MoE / Push-60 legacy branches pruned** = **~6,900+ lines of dead code permanently removed**.

### 2.2 Audit of All 16 Modified Files in `r18_stage/vllm_ascend/ops/`

| # | Modified File (`vllm_ascend/ops/...`) | Diff | Verdict | Production Disposition |
|---|---|---:|---|---|
| 1 | `fused_moe/deepgemm_mega_moe.py` | +150/- | **DROP / REVERT** | R4/R7 DeepGEMM MegaMoE zero-pad workarounds; unused under Pure-TP8 MXFP4 MoE. Do NOT port. |
| 2 | `fused_moe/fused_moe.py` | +139/- | **SLIM KEEP (PR 5)** | Remove `prepare_neon_n1_head` / `rsi_pure_tp8_moe` hooks; keep only clean `TP8FP4MoEBackend` registration & `mx_activation_output` (~40L). |
| 3 | `fused_moe/moe_comm_method.py` | +9 | **KEEP (PR 5)** | Clean TP8 pure-local comm method enum/routing for `LowLatencyDecodeConfig`. |
| 4 | `fused_moe/prepare_finalize.py` | +98/- | **SLIM KEEP (PR 5)** | Keep only zero-copy TP8 prepare/finalize needed by `TP8FP4MoEBackend`; drop DeepGEMM R4 hacks. |
| 5 | `fused_moe/routed_experts.py` | +31/- | **KEEP (PR 5)** | Clean weight-view hook for MXFP4 TP8 routed experts. |
| 6 | `packaged_attention.py` | +214/- | **KEEP (PR 4)** | Live QLI/QSLI packaged attention fast-path dispatch calling `dsv41_kernels.attention`. |
| 7 | `register_custom_ops.py` | +7 | **KEEP (PR 5)** | Register clean `vllm::dsv41_fused_decode_layer` custom op (replacing `dsa_v41_forward_mhc` / `dsa_v41_forward_mhc_w4b`). |
| 8 | `rope_dsv4.py` | +22 | **KEEP (PR 4)** | Delegate 2-pair row gather to `dsv41_kernels.attention.gather_rope_rows`. |
| 9 | `triton/block_table/compute_slot_mappings.py` | +63 | **KEEP (PR 4)** | Fast short-decode slot mapping path (gated by `LowLatencyDecodeConfig`). |
| 10 | `triton/compressor/compressor_triton.py` | +53 | **KEEP (PR 4)** | Fast B=1 compressor path for C2 source layers. |
| 11 | `triton/engram_gate.py` | +70/- | **KEEP (PR 2)** | Live TP8 Engram gate fusion (Win #56 GUARD54). |
| 12 | `triton/engram_lookback.py` | +14 | **KEEP (PR 2)** | Live Engram lookback buffer alignment for ACLGraph capture. |
| 13 | `triton/quantize_mxfp4_indexer.py` | +316/- | **MOVE KERNEL -> `.whl` (PR 4)** | Move custom 6-row MXFP4 indexer quant/pack kernels into `dsv41_kernels.attention.indexer_mxfp4`; keep thin dispatch in `vllm-ascend`. |
| 14 | `triton/sample/categorical_sample.py` | +77/- | **REBASE CAREFULLY (PR 3)** | **UPSTREAM DRIFT ALERT (`+343L` in `96e218c`)!** Keep only clean TP8 verify/sample delegation hook to `dsv41_kernels.spec_decode`. |
| 15 | `triton/spec_decode/prepare_dflash_inputs.py` | +196 | **MOVE KERNELS -> `.whl` (PR 3)** | Move `_rsi41_stage_draft` & `_rsi41_target_inputs` Triton kernels into `dsv41_kernels.spec_decode.step_staging`; keep thin call in `vllm-ascend`. |
| 16 | `vocab_parallel_embedding.py` | +67/- | **KEEP (PR 3)** | Clean `dsv41_kernels.spec_decode.lmhead` & OPT-54 embed slot delegation. |

### 2.3 Embedded-Kernel Extraction Table (Non-`ops/` -> `dsv41_kernels`)

| Source File in `r18_stage` | Embedded Kernel(s) & Lines | Target Module in `dsv41_kernels` | Notes |
|---|---|---|---|
| `models/deepseek_v41/mixed_quant_attention.py` | `_publish_full_index` (`@triton.jit`, L73), `_r32_compile` / `_source_consumer` (`@d.jit` + `@kernel`, L318-750) | `dsv41_kernels.attention.source_consumer` | Expose BOTH standalone kernel AND native `@dsl.jit` `source_consumer_short_stage(...)` so `compose.py` replaces `_rsi_opt71_consumer_4in1.py` cleanly. |
| `models/deepseek_v41/engram/layer.py` | 4 CANNbotDSL kernels (`@kernel` L210, L352, L518, L551 + `@d.jit` L468) | `dsv41_kernels.engram.layer_dsl` | Remove all CANNbotDSL code from `engram/layer.py`. |
| `models/deepseek_v41/engram/embedding.py` | 3 `@triton.jit` kernels (L792, L809, L969 - GUARD54 dual-table lookup) | `dsv41_kernels.engram.embedding_triton` | **UPSTREAM DRIFT ALERT (`+108L` in `96e218c`)!** Extraction makes rebase clean. |
| `models/deepseek_v41/engram/hash_state.py` | 1 `@triton.jit` kernel (L23 - GUARD54 rolling hash) | `dsv41_kernels.engram.hash_triton` | Pure tensor API; zero `vllm_ascend` dependency. |
| `models/deepseek_v41/engram/model_state.py` | 1 `@triton.jit` kernel (L37 - graph-safe state update) | `dsv41_kernels.engram.state_triton` | Pure tensor API. |
| `models/deepseek_v41/dspark.py` | `_draft_embedding_hc5` (`@triton.jit`, L884), `_compile_m10_context` (`@d.jit` L981 + `@kernel` L1092) | `dsv41_kernels.spec_decode.{draft_embed_hc,draft_context}` | Unify `_compile_m10_context` with OPT-70 (`_rsi_opt70_context.py`). |
| `quantization/methods/w8a8/w8a8_mxfp8.py` | `_compile_rsi42_mx` (`@d.jit` L106 + 2x `@kernel` L156, L164) | `dsv41_kernels.moe.mxfp8_linear` | Removes CANNbotDSL code from `quantization/`. |
| `worker/v2/spec_decode/rejection_sampler_utils.py` | 5 `@triton.jit` kernels (L53, L657, L669, L821, L856) + 1 CANNbotDSL `@kernel` (L760-813) | `dsv41_kernels.spec_decode.rejection_sampler` | Clean functional API called from `rejection_sampler_utils.py`. |
| `attention/dsa_v41.py` | `_draft_swa_inputs5` (`@triton.jit`, L4072) | `dsv41_kernels.attention.draft_swa_inputs` | Eliminates Triton kernel from `dsa_v41.py`. |

---

## 3. Standalone `.whl` Architecture (`ascend-dsv41-kernels` / `dsv41_kernels`)

### 3.1 Package Layout & Dependency Boundary

~~~text
D:/RSI/ascend-dsv41-kernels/
|-- pyproject.toml                       # hatchling, name="ascend-dsv41-kernels", deps=["torch","torch-npu","triton","cannbotdsl"]
|-- README.md
|-- docs/
|   `-- ARCHITECTURE_RFC.md              # This RFC (single source of truth)
|-- src/
|   `-- dsv41_kernels/
|       |-- __init__.py                  # Exports __version__, ABI_VERSION, check_compatibility, 6 subpackages
|       |-- py.typed                     # PEP 561 marker
|       |-- version.py                   # __version__ = "0.1.0", CHAMPION_BASELINE = "ba7e58d"
|       |-- abi.py                       # ABI_VERSION = "1.0", CapabilityReport, check_compatibility(device)
|       |-- _internal/
|       |   |-- __init__.py
|       |   |-- capabilities.py          # 950DT / 32-AIC / 64-AIV / CANN 9.3 runtime probe
|       |   |-- scratch.py               # Thread-safe eager & ACLGraph capture scratch pools (W4A, MHC, FP4)
|       |   `-- sync_contract.py         # Central Hardware BlockSync flag_id registry (flag_id 0..15)
|       |-- comm/                        # Subpackage 1: UbMem TP8 Communication [Astra]
|       |   |-- __init__.py
|       |   |-- config.py                # UbMemConfig
|       |   |-- ubmem_dsl.py             # AllReduce, AllGather, Large2D-AG, ZB-AG CANNbotDSL kernels
|       |   `-- ubmem_runtime.py         # UbMemWindowContext, order_ubmem_after, wait_for_ubmem_producer
|       |-- attention/                   # Subpackage 2: MLA/SWA/QKV/Source-Consumer/Indexer [Sol]
|       |   |-- __init__.py
|       |   |-- config.py                # AttentionKernelConfig (incl. replicated_qkv_projection for 950PR)
|       |   |-- qsmla_n8_dsl.py          # Native @dsl.jit mla_decode_stage + standalone compiler
|       |   |-- qsmla_n8.py              # AICPU metadata planner, workspace allocator, standalone runner
|       |   |-- r21_projection.py        # Native @dsl.jit r21_projection_stage + standalone QKV+RoPE+KV-write
|       |   |-- qkv_prelude.py           # Standalone QKV prelude, qnorm_mx6, qb_rope
|       |   |-- swa_kv.py                # Live swa_kv_write + ctx3_kv_write
|       |   |-- c2_compress.py           # Single-request C2 compression & 6-row projection
|       |   |-- source_cache.py          # 6-row source projection/compression + OPT-68/69 L20 short source
|       |   |-- source_consumer.py       # _publish_full_index + native @dsl.jit source_consumer_short_stage
|       |   |-- indexer_mxfp4.py         # Extracted MXFP4 indexer quant/pack kernels
|       |   |-- decode_plan.py           # Triton decode_plan & qli_plan
|       |   |-- qsli_decode.py           # Triton 6-row QSLI decode schedule
|       |   |-- opt41_meta.py            # Triton OPT-41B fused attention metadata + Engram history
|       |   |-- rope_rows.py             # Triton 2-pair RoPE row gather
|       |   `-- draft_swa_inputs.py      # Extracted _draft_swa_inputs5 Triton kernel
|       |-- moe/                         # Subpackage 3: Pure-TP8 MXFP4 MIX MoE [Sol]
|       |   |-- __init__.py
|       |   |-- config.py                # FP4MoEConfig (slices=4, pramp_mode=1, dn_pramp, midu_bal, tsplit, fast_gate)
|       |   |-- fp4_primitives.py        # Shared shape constants, DownProjection, gate_topk_fast, SwiGLU/MXFP4 helpers
|       |   |-- fp4_moe.py               # Native @dsl.jit fp4_moe_stage + standalone FP4 MoE compiler
|       |   |-- tp8_fp4_runner.py        # Weight repacking (pack_w13_fp4, pack_w2_fp4) & TP8FP4MoERunner
|       |   `-- mxfp8_linear.py          # Extracted _compile_rsi42_mx odd-K MXFP8 GEMM
|       |-- fused_layer/                 # Subpackage 4: Unified Multi-Stage Fused Decode Layer [Sol]
|       |   |-- __init__.py
|       |   |-- spec.py                  # FusedLayerSpec, FrontEndKind, BackEndKind, tensor bundle dataclasses
|       |   |-- hc_pre_norm.py           # OPT-54 initial_hc_pre_norm + M9 gate_hc tail collapse
|       |   |-- mhc.py                   # Standalone MegaMHC (run_mhc_into)
|       |   |-- w4a.py                   # Native @dsl.jit w4a_push32_mhc_stage (PLINEAR + front_prefetch + N1-Head)
|       |   |-- w4b.py                   # Native @dsl.jit w4b_push40_mhc_stage (V6 zb_ll + R19 + optional W4B PLINEAR)
|       |   `-- compose.py               # Native @kernel(schedmode=1) composer replacing _rsi_opt59 + _rsi_opt71
|       |-- engram/                      # Subpackage 5: TP8 Engram Fused Kernels [Astra]
|       |   |-- __init__.py
|       |   |-- layer_dsl.py             # Extracted 4 CANNbotDSL kernels from engram/layer.py
|       |   |-- embedding_triton.py      # Extracted GUARD54 dual-table lookup Triton kernels
|       |   |-- hash_triton.py           # Extracted rolling hash Triton kernel
|       |   `-- state_triton.py          # Extracted graph-safe Engram state Triton kernel
|       `-- spec_decode/                 # Subpackage 6: LMHead, DSpark Markov, Verify/Sample [Astra]
|           |-- __init__.py
|           |-- lmhead.py                # R18 TP8 BF16/MXFP8 LMHead + UbMem AG
|           |-- lmhead_greedy.py         # OPT-66B BF16 LMHead + Idle-AIV Greedy local-winner fusion
|           |-- draft_embed_hc.py        # Extracted _draft_embedding_hc5 Triton kernel
|           |-- draft_context.py         # Unified m10_context + OPT-70 fused fc+AG+context
|           |-- markov.py                # OPT-65A/B TP8 DSpark Markov chain & swa_plan5
|           |-- verify_dsl.py            # Fused CANNbotDSL TP8 verify + greedy/stochastic sampler
|           |-- verify.py                # TP8VerifyRunner & OPT-41B post-stage adapter
|           |-- rejection_sampler.py     # Extracted Triton + CANNbotDSL kernels from rejection_sampler_utils.py
|           |-- dspark_glue.py           # R17A short-decode Triton glue kernels
|           `-- step_staging.py          # Extracted OPT-41B _rsi41_stage_draft & _rsi41_target_inputs
`-- tests/
    |-- test_import_isolation.py         # Enforces L1 (zero vllm/vllm_ascend imports) & L2/L3 static gates
    |-- test_abi_and_configs.py          # CPU unit tests for configs, specs, flag_id registry
    `-- npu/                             # Opt-in 950DT NPU exactness & ACLGraph tests
~~~

### 3.2 Stable Public API Contract (Version/ABI + 6 Subpackages)

All public configs are `@dataclass(frozen=True, slots=True)`. All tensor arguments are explicit `torch.Tensor` (zero `vllm` / `vllm_ascend` objects, zero `os.environ` reads).

#### 0. Version & ABI (`dsv41_kernels.abi`)
~~~python
ABI_VERSION: str = "1.0"

@dataclass(frozen=True, slots=True)
class CapabilityReport:
    abi_version: str
    package_version: str
    cannbotdsl_available: bool
    triton_available: bool
    cube_cores: int
    vector_cores: int
    eligible_950dt_tp8: bool
    reason: str

def check_compatibility(device: torch.device | int | None = None) -> CapabilityReport: ...
~~~

#### 1. Communication (`dsv41_kernels.comm`)
~~~python
@dataclass(frozen=True, slots=True)
class UbMemConfig:
    world_size: int = 8
    num_slots: int = 8
    poll_pause_cycles: int = 8
    enable_large_ag_2d: bool = True
    enable_engram_ag_2d: bool = True
    enable_zb_ag: bool = True

class UbMemWindowContext:
    # Owns UbMem TP8 window, HCCL peer links, and collective kernels (zero attention/MoE coupling).
    @classmethod
    def create(
        cls,
        device_group: torch.distributed.ProcessGroup,
        cpu_group: torch.distributed.ProcessGroup | None,
        rank_in_group: int,
        config: UbMemConfig = UbMemConfig(),
    ) -> UbMemWindowContext | None: ...

    @property
    def window(self) -> torch.Tensor: ...
    @property
    def rank(self) -> int: ...
    @property
    def world_size(self) -> int: ...

    def all_reduce(self, tensor: torch.Tensor, out: torch.Tensor | None = None) -> None: ...
    def all_gather(self, tensor: torch.Tensor, out: torch.Tensor) -> None: ...
    def all_gather_dim(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor: ...
    def all_gather_last_dim_2d(self, tensor: torch.Tensor) -> torch.Tensor: ...
    def close(self) -> None: ...

@contextmanager
def order_ubmem_after(stream: torch.npu.Stream) -> Iterator[None]: ...
def wait_for_ubmem_producer() -> None: ...
~~~

#### 2. Attention (`dsv41_kernels.attention`)
~~~python
@dataclass(frozen=True, slots=True)
class AttentionKernelConfig:
    batch_consistency: bool = False
    score_ring_depth: int = 4
    replicated_qkv_projection: bool = True   # True on 950DT (R21B); set False on 950PR (P-Regime -126us)

def build_qsmla_n8_metadata(
    ori_topk_length: torch.Tensor, cmp_topk_length: torch.Tensor, *,
    cu_seqlens_q: torch.Tensor, num_heads_q: int = 8, num_heads_kv: int = 1,
    head_dim: int = 512, quant_mode: int = 1, has_ori_kv: bool = True,
    has_cmp_kv: bool = True, split_kv: bool = True,
) -> torch.Tensor: ...

def run_qsmla_n8(
    q: torch.Tensor, ori_kv: torch.Tensor, ori_sparse_indices: torch.Tensor,
    ori_block_table: torch.Tensor, ori_topk_length: torch.Tensor,
    out: torch.Tensor, sinks: torch.Tensor, cu_seqlens_q: torch.Tensor,
    metadata: torch.Tensor, scale: float, *,
    cmp_kv: torch.Tensor | None = None, cmp_sparse_indices: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None, cmp_topk_length: torch.Tensor | None = None,
    config: AttentionKernelConfig = AttentionKernelConfig(),
) -> None: ...

# Additional pure-tensor entry points:
# run_qkv_prelude, run_qnorm_mx6, run_qb_rope, run_swa_kv_write, run_ctx3_kv_write,
# run_source_cache_publish, run_source_consumer, run_c2_compress, run_opt41_attn_meta,
# run_decode_plan, run_qsli_decode, gather_rope_rows, run_draft_swa_inputs5, quantize_mxfp4_indexer
~~~

#### 3. MoE (`dsv41_kernels.moe`)
~~~python
@dataclass(frozen=True, slots=True)
class FP4MoEConfig:
    slices: int = 4
    pramp_mode: int = 1        # 0=off, 1=P-Ramp+early_al1 (target), 2=pure P-Ramp
    dn_pramp: bool = True
    midu_bal: bool = True
    tsplit: bool = True
    fast_gate: bool = True

def pack_w13_fp4(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
def pack_w2_fp4(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

class TP8FP4MoERunner:
    # Standalone TP8 MXFP4 MoE runner (for layers not fused into 4-in-1).
    def __init__(self, *, draft: bool = False, config: FP4MoEConfig = FP4MoEConfig()) -> None: ...
    def run(
        self, hidden_states: torch.Tensor, weights: FP4MoEWeights, ubmem_ctx: UbMemWindowContext, *,
        mhc_mode: int = -1, mhc_inputs: MHCInputs | None = None,
        mhc_outputs: MHCOutputs | None = None, w4b_plinear: bool = False,
    ) -> torch.Tensor: ...

def run_mxfp8_odd_k_linear(...) -> torch.Tensor: ...
~~~

#### 4. Fused Decode Layer (`dsv41_kernels.fused_layer`) - Primary Strategy Entry Point
~~~python
class FrontEndKind(Enum):
    NONE = "none"                              # Standalone W4A (+ optional N1 / W4B)
    MLA_ONLY = "mla_only"                      # Source MLA + W4A (+ N1 / W4B) [OPT-59 non-R21]
    R21_MLA = "r21_mla"                        # R21 QKV+RoPE+KV + MLA/SWA + W4A (+ N1 / W4B) [OPT-59 R21]
    SOURCE_CONSUMER_SHORT = "consumer_short"   # Short C1 consumer (used<=512) + MLA + W4A + N1-Full [OPT-71]

class BackEndKind(Enum):
    W4A_ONLY = "w4a_only"                      # AttnEpilogue + Push32 AR + MegaMHC
    W4A_N1_HEAD = "w4a_n1_head"                # + N1-Head (Gate + TopK + x_fp4 + Shared W13)
    W4A_N1_FULL = "w4a_n1_full"                # + FP4 MoE + W4B Push40 AR + Next-Layer MegaMHC (4-in-1)

@dataclass(frozen=True, slots=True)
class FusedLayerSpec:
    num_tokens: int                            # 6 (Target) or 5 (DSpark)
    front_end: FrontEndKind
    back_end: BackEndKind
    swa_only: bool                             # True=SWA (swa32), False=FullMLA (compact32)
    quant_mode: int = 1                        # 1=emit MXFP8 y_fp8/y_sf, 0=BF16 only
    projection_stride: int = 6                 # 6 or 32
    w4b_mhc_mode: int = 2                      # -1=none, 0=next mHC BF16, 2=next mHC + QKV MXFP8
    w4b_gsf_stride: int = 6                    # 6 or 32
    w4a_plinear: bool = True
    w4a_front_prefetch: bool = True
    n1_sh_early: bool = False                  # Matches ba7e58d champion (NEON_N1_SH_EARLY=0)
    w4b_zb_ll: bool = False                    # Champion uses W4B_V6=0 (aiv 40 barrier); W4B_V6=1 regressed +35.9us on 8-card 45108
    fp4_moe: FP4MoEConfig = FP4MoEConfig()
    consumer_pages: int = 0                    # OPT-71 short consumer layout dims
    consumer_pitch: int = 0
    consumer_capacity: int = 0
    consumer_dtype: torch.dtype = torch.bfloat16

def compile_fused_decode_layer(spec: FusedLayerSpec) -> Callable[..., None]: ...
def fused_decode_layer(
    spec: FusedLayerSpec, ubmem_ctx: UbMemWindowContext,
    attn_bundle: FusedAttentionBundle, mhc_bundle: FusedMHCBundle,
    moe_bundle: FusedMoEBundle | None = None,
    front_bundle: R21FrontBundle | ConsumerShortFrontBundle | None = None,
) -> FusedLayerResult: ...
def run_initial_hc_pre_norm(...) -> InitialHCResult: ...
def run_gate_hc_tail_collapse(...) -> torch.Tensor: ...
def run_mhc_into(...) -> tuple[torch.Tensor, ...]: ...
~~~

#### 5. Engram (`dsv41_kernels.engram`) & 6. Spec Decode (`dsv41_kernels.spec_decode`)
~~~python
# dsv41_kernels.engram
def run_engram_hash_and_lookup(...) -> tuple[torch.Tensor, ...]: ...
def run_engram_layer_fused(...) -> torch.Tensor: ...
def run_engram_state_update(...) -> None: ...

# dsv41_kernels.spec_decode
def run_tp8_lmhead(...) -> tuple[torch.Tensor, torch.Tensor | None]: ...
def run_draft_embedding_hc5(...) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: ...
def run_draft_context_fused(...) -> None: ...
def run_tp8_dspark_markov_chain(...) -> torch.Tensor | None: ...
def run_tp8_verify_and_sample(...) -> VerifyOutput: ...
def run_opt41_target_staging(...) -> torch.Tensor | None: ...
def run_opt41_draft_staging(...) -> None: ...
def run_dspark_glue(...) -> None: ...
~~~

### 3.3 Eliminating `.read_text().replace(...)`: Native `@dsl.jit` Modular Composition

In `r18_stage`, `_rsi_opt71_consumer_4in1.py` patched `_rsi_opt59.py` via `Path.read_text().replace(...)` + `ast.parse`, which in turn patched `_rsi_neon_attn_push_mhc.py`, `_rsi_r21_mega.py`, and `_rsi_qsmla_n8_dsl.py` into temporary files. This fragile 3-layer hack existed solely because each stage was originally authored as a top-level `@kernel` with hardcoded buffers and module-level mutable globals (`_ADDR_VEC_OVERRIDE`).

**Zero-Overhead Replacement (`dsv41_kernels/fused_layer/compose.py`)**:
1. Every stage is exported as a pure `@dsl.jit` builder parameterized by `dsl.Constexpr` flags (zero runtime branches):
   - `build_r21_projection_stage(rows, projection_stride, has_cmp)` -> `@dsl.jit`
   - `build_source_consumer_short_stage(pages, pitch, capacity, pdtype, stride, score_ring_depth)` -> `@dsl.jit`
   - `build_mla_decode_stage(has_cmp, addr_mode, score_ring_depth, wait_front_event)` -> `@dsl.jit` (no `_ADDR_VEC_OVERRIDE`)
   - `build_w4a_stage(spec, after_mla=...)` -> `@dsl.jit` accepting explicit `pre_a: Buffer | None, pre_s: Buffer | None` L1 handles and explicitly issuing `set_mmad_direction("m")` / `set_fp32_mode()` / `enable_fp8()` inside `if dsl.const_expr(after_mla):` (replacing `_rsi_opt59.py` regex `re.sub`)
   - `build_fp4_moe_stage(spec)` -> `@dsl.jit`
   - `build_w4b_stage(spec)` -> `@dsl.jit`
2. `compile_fused_decode_layer(spec)` wraps the selected stages into **one single `@kernel(schedmode=1)`**, preserving exact L1 address reuse of `(pre_a, pre_s)` across `onchip_rewind(reset_sync_id=False)` and generating **identical Bisheng IR with 0.0 µs overhead**:

~~~python
@cache
def compile_fused_decode_layer(spec: FusedLayerSpec):
    front_fn = _build_front_stage(spec)       # None | r21_projection_stage | source_consumer_short_stage
    attn_fn = _build_attn_stage(spec)         # None | mla_decode_stage(has_cmp=not spec.swa_only, addr_mode=...)
    w4a_fn = build_w4a_stage(spec, after_mla=(attn_fn is not None))
    fp4_fn = build_fp4_moe_stage(spec) if spec.back_end == BackEndKind.W4A_N1_FULL else None
    w4b_fn = build_w4b_stage(spec) if spec.back_end == BackEndKind.W4A_N1_FULL else None

    @kernel(schedmode=1)
    def _fused_decode_kernel(*args):
        # Stage 0: Optional front-end (R21 or Short C1 Consumer)
        if dsl.const_expr(front_fn is not None):
            front_fn(*front_args)
            onchip_rewind(reset_sync_id=False)

        # Stage 1: Optional retained L1 prefetch of WO_A[0:1024, 32] + scale before MLA
        pre_a = pre_s = None
        if dsl.const_expr(attn_fn is not None and spec.w4a_front_prefetch):
            pre_a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((1024, 32)), data_format="nz")
            pre_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")
            if is_aic():
                _issue_woa_l1_preload(pre_a, pre_s, woa_gm, woa_sf_gm, core)

        # Stage 2: Optional MLA/SWA attention (writes o_gm directly)
        if dsl.const_expr(attn_fn is not None):
            attn_fn(*attn_args)
            global_sync_all()
            onchip_rewind(reset_sync_id=False)
            if dsl.const_expr(spec.w4a_front_prefetch):
                pre_a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((1024, 32)), data_format="nz")
                pre_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")

        # Stage 3: W4A + Push-32 AR + MegaMHC (+ optional N1-Head), consuming pre_a/pre_s cleanly
        w4a_fn(*w4a_args, pre_a=pre_a, pre_s=pre_s)

        # Stage 4 & 5: Optional FP4 MoE + W4B Push-40 AR + Next-Layer MegaMHC
        if dsl.const_expr(fp4_fn is not None):
            onchip_rewind(reset_sync_id=True)
            fp4_fn(*fp4_args)
            _w4b_entry_fence(spec)
            onchip_rewind()
            w4b_fn(*w4b_args)

    return dsl.compile(_launch, *specs)
~~~

#### Centralized Hardware `BlockSync` `flag_id` Registry (`dsv41_kernels/_internal/sync_contract.py`)

| Stage | Rewind After Stage | Reserved `flag_id`s | Owner |
|---|---|---|---|
| **FrontEnd (R21 / Short Consumer)** | `onchip_rewind(reset_sync_id=False)` | `8` (cube QKV), `9` (vec Q-norm), `10` (vec->MLA arrive) | `attention/{r21_projection,source_consumer}` |
| **MLA / SWA (`qsmla_n8_dsl`)** | `global_sync_all()` + `onchip_rewind(reset_sync_id=False)` | `9` (`addr_bar_flag`), `10` (consumes FrontEnd arrive) | `attention/qsmla_n8_dsl` |
| **W4A + N1-Head (`w4a.py`)** | `onchip_rewind(reset_sync_id=True)` | `0` (`s1_v2c`/Gate), `1` (`s2_c2v`/Gate), `2` (`s3_v2c`/Sh13), `4` (`x_fp4`->AIC), `5` (`sh13`->AIV), `6` (`meta`->AIC), `8` (`s2_v2v`), `9` (`s5_a`/`s_n1_meta`), `10` (`s5_b`), `11` (`s5_c`) | `fused_layer/w4a.py` |
| **FP4 MoE (`fp4_moe.py`)** | `onchip_rewind(reset_sync_id=False)` | `0` (`sh_q_ready`), `1` (`t9a`), `3` (`t10a`), `4` (`t10b`), `5` (`t9b`), `11` (`down_w0`), `12` (`down_ready`) | `moe/fp4_moe.py` |
| **W4B Push-40 + mHC (`w4b.py`)** | Kernel exit | `3` (`s_ar_a`), `4` (`s_ar_b`), `5` (`s_ar_c`), `7` (non-R19 `down_aic2vec`), `11` (`p8_sync`) | `fused_layer/w4b.py` |

> **Hard Contract**: No kernel may hardcode raw integer `flag_id`s outside `sync_contract.py`.

### 3.4 Eliminating Cross-Layer Piercing (`DeepSeekV41DecoderLayer` Strategy Delegation)

~~~mermaid
flowchart LR
    subgraph Old["Legacy RSI Architecture (BANNED)"]
        L_old["DeepSeekV41DecoderLayer"] --> A_old["dsa_v41_forward_mhc_w4b (in attention/dsa_v41.py)"]
        A_old -- "smuggles n1_bundle + w4b_mhc" --> Q_old["rsi_qsmla_n8 (opt59_epilogue callback)"]
        Q_old -- "3-layer string patch" --> O59["_rsi_opt59 / _rsi_opt71"]
        A_old -- "pierces MoE" --> M_old["fused_moe.prepare_neon_n1_head"]
    end

    subgraph New["Production Delivery Architecture (REQUIRED)"]
        L_new["DeepSeekV41DecoderLayer"] --> S_new["FusedDecodeLayerStrategy (models/deepseek_v41/low_latency_strategy.py)"]
        S_new -- "reads config" --> CFG["LowLatencyDecodeConfig"]
        S_new -- "gathers attn + moe + mhc tensors" --> OP["torch.ops.vllm.dsv41_fused_decode_layer"]
        OP --> WHL["dsv41_kernels.fused_layer.fused_decode_layer"]
        L_new -. "standard / fallback path" .-> A_new["dsa_v41.py (PURE Attention)"]
        L_new -. "standard / fallback path" .-> M_new["fused_moe (PURE MoE)"]
    end
~~~

`DeepSeekV41DecoderLayer` already owns `self.self_attn`, `self.mlp`, `self.hc_attn_*`, `self.hc_mlp_*`, and receives `next_layer`. Delegating to `FusedDecodeLayerStrategy` moves all cross-submodule fusion orchestration to the layer level: **`vllm_ascend/attention/dsa_v41.py` has ZERO MoE imports, ZERO `n1_bundle`, ZERO `w4b_mhc_inputs`, and shrinks by ~1,200 LOC.**

---

## 4. External Configuration Contract & `vllm_ascend/patch/` Hook

### 4.1 Single User-Facing Configuration (`LowLatencyDecodeConfig`)

Following upstream `vllm-ascend` `96e218c` patterns in `vllm_ascend/ascend_config.py` (`EplbConfig.from_additional_config`, `QuantizedAllReduceConfig`, `validate_additional_config_bool`):

- **Default 58-Win Champion CLI (Single Entry Point)**:
  ~~~bash
  --additional-config '{"dsv41_low_latency_tp8": true}'
  ~~~
- **Structured Override Form (Optional, e.g. 950PR or Win #59 `W4B PLINEAR`)**:
  ~~~bash
  --additional-config '{"dsv41_low_latency_tp8": {"enabled": true, "w4b_plinear": true, "replicated_qkv_projection": false}}'
  ~~~

~~~python
@dataclass
class LowLatencyDecodeConfig:
    # Configuration for DeepSeek-V4.1 TP8 low-latency decode fast path (Ascend 950DT / 950PR).
    enabled: bool = False
    # Core pipeline switches (all True by default when enabled=True -> exact 58-Win ba7e58d profile)
    enable_ubmem_comm: bool = True
    enable_fp4_tp8_moe: bool = True
    enable_fused_4in1_layer: bool = True          # OPT-59 + N1-Full + OPT-71 short consumer
    enable_engram_fused: bool = True              # GUARD54 + fused Engram layer kernels
    enable_spec_decode_fast_path: bool = True     # OPT-41B + OPT-65/66B/70 + R18 LMHead + DSpark Markov
    # Explicit hardware / experimental toggles
    enable_dspark_4in1: bool = False              # Off in 58-Win champion (R36 paused)
    replicated_qkv_projection: bool = True        # True on 950DT (R21B); set False on Ascend 950PR (P-Regime -126us)

    @classmethod
    def from_additional_config(cls, raw: bool | dict[str, Any] | None) -> "LowLatencyDecodeConfig": ...
~~~

**Environment Variable Collapse Policy**:
- All 60+ `VLLM_ASCEND_RSI_*` environment variables are **removed** from `vllm_ascend/envs.py` and `docs/source/user_guide/configuration/env_vars.md`.
- Every 58-Win active optimization (`UBMEM_ALLREDUCE`, `NEON_ATTN_PUSH_MHC`, `NEON_W4A_V5`, `NEON_W4A_PLINEAR`, `W4A_FRONT_PREFETCH`, `NEON_LL_SAFE`, `NEON_FAST_GATEMM`, `NEON_N1_HEAD`, `NEON_N1_FULL`, `NEON_N1_SH_EARLY`, `NEON_FP4_MOE`, `NEON_FP4_SLICES=4`, `NEON_W4B_V2/V3/V4/V6`, `R19_W4B`, `NEON_W4B_PRAMP=1`, `NEON_W4B_DN_PRAMP`, `NEON_W4B_MIDU_BAL`, `NEON_W4B_TSPLIT`, `OPT59_R21_W4A`, `OPT59_SOURCE_W4A`, `OPT71_SHORT`, `OPT66B`, `OPT68/69`, `OPT70`, `OPT41_STEP`, `OPT41_ATTN_META`, `OPT54_EMBED/STAGE`, `OPT61`, `OPT62`, `OPT72B`, `GUARD54`, `M8_RESOLVE`, `M9_TAIL`, `NEON_LARGE_AG`, `NEON_ENGRAM_AG`, `NEON_ZB_AG`, `R16B`, `DSPARK_GLUE_OPT`, `QSMLA_N8_DECODE/SPLIT`) is **enabled automatically** by `LowLatencyDecodeConfig(enabled=True)`.
- At startup, `AscendConfig` validates `dsv41_kernels.check_compatibility()` (`ABI_VERSION == "1.0"`, TP=8, 950DT/950PR) and fails fast with a clear actionable message if `ascend-dsv41-kernels` is missing or ABI-mismatched.

### 4.2 Upstream `vllm` OPT-41B 2-Hook Isolation (`vllm_ascend/patch/`)

Zero modifications to upstream `vllm` are permitted. Both OPT-41B hooks (`+45/-17` lines in `vllm` `GPUModelRunner`) are isolated cleanly in **`vllm_ascend/patch/worker/patch_dsv41_decode_step.py`** (registered in `vllm_ascend/patch/worker/__init__.py`):

1. **Hook 1 (`GPUModelRunner.sample_tokens`)**: Wraps `sample_tokens`; when `_dsv41_step_slot` is active (`LowLatencyDecodeConfig.enabled and enable_spec_decode_fast_path`), invokes `self._dsv41_post_stage(...)` and uses contiguous slice `copy_` for single-request `draft_tokens` instead of fancy indexing.
2. **Hook 2 (`DFlashSpeculator.propose`)**: Skips redundant `draft_kv_cache_group_ids` staging and `_prepare_graph_replay()` when `input_batch._dsv41_staged` confirms OPT-41B already staged all 6 context rows on device.
3. **Zero-Impact Guarantee**: When `dsv41_low_latency_tp8` is `False` (default), the wrapper short-circuits on a single boolean/attribute check with zero behavior change to any other model or test suite.

---

## 5. 5-PR Upstream Integration Plan (Base: `vllm-ascend-delivery` @ `96e218c`)

### 5.1 Upstream Drift Alert (`fdc6fdf..96e218c`)

Static diff of `fdc6fdf..96e218c` in `D:/RSI/vllm-ascend-delivery` shows **13 overlapping files** with **3 high-drift zones** requiring surgical rebase (NEVER blind copy-paste from `r18_stage`):
1. **`vllm_ascend/ops/triton/sample/categorical_sample.py`** (`+343L` upstream refactor) -> **Astra (PR 3)**
2. **`vllm_ascend/worker/v2/attn_utils.py`** (`215L` upstream refactor) -> **Astra (PR 3)**
3. **`vllm_ascend/models/deepseek_v41/engram/embedding.py`** (`+108L` upstream changes) -> **Astra (PR 2)**
*(Minor drift also in `platform.py` 60L, `model_runner.py` 69L, `speculator.py` 33L, `model_states/default.py` 31L, `npu_communicator.py` 20L, `model.py` 14L, `dsa_v41.py` 11L, `engram/model_state.py` 10L, `dsa_v1.py` 6L, `w8a8_mxfp8.py` 5L.)*

### 5.2 Exact 5-PR Breakdown & Dependency DAG

~~~mermaid
flowchart LR
    W1[".whl Base + comm/engram/spec_decode (Astra)"] --> PR1["PR 1: Config + Patch + UbMem Comm (Astra)"]
    PR1 --> PR2["PR 2: Engram Fast Path (Astra)"]
    PR1 --> PR3["PR 3: Spec-Decode + Worker v2 + LMHead (Astra)"]
    W2[".whl attention/moe/fused_layer (Sol)"] --> PR4["PR 4: Pure Attention + Indexer + Source/Consumer (Sol)"]
    PR1 --> PR4
    PR4 --> PR5["PR 5: TP8 FP4 MoE + FusedDecodeLayerStrategy (Sol)"]
    PR2 --> PR5
    PR3 --> PR5
~~~

| PR # | Owner | Scope in `vllm-ascend-delivery` (`96e218c`) | Exact Files Touched |
|---|---|---|---|
| **PR 1** | **Astra** | **Config, ABI Gate, OPT-41B Patch & UbMem Communicator** | `ascend_config.py`, `platform.py`, `distributed/ubmem_comm.py` (new thin adapter), `distributed/device_communicators/npu_communicator.py`, `patch/worker/patch_dsv41_decode_step.py` (new), `patch/worker/__init__.py` |
| **PR 2** | **Astra** | **TP8 Engram Low-Latency Integration** | `models/deepseek_v41/engram/{layer,embedding,hash_state,model_state,edp_buffer}.py`, `ops/triton/engram_gate.py`, `ops/triton/engram_lookback.py` (delegating to `dsv41_kernels.engram`) |
| **PR 3** | **Astra** | **Spec-Decode, OPT-41B/72B Worker v2 & TP8 LMHead** | `worker/device_metadata.py`, `worker/v2/{aclgraph_utils,attn_utils,model_runner}.py`, `worker/v2/model_states/default.py`, `worker/v2/spec_decode/dspark/speculator.py`, `worker/v2/spec_decode/rejection_sampler_utils.py`, `ops/vocab_parallel_embedding.py`, `ops/triton/sample/categorical_sample.py`, `ops/triton/spec_decode/prepare_dflash_inputs.py` |
| **PR 4** | **Sol** | **Pure Attention, QKV Prelude, Source/Consumer & MXFP4 Indexer** | `attention/{dsa_v1,dsa_v41}.py` (**ZERO MoE imports**), `models/deepseek_v41/{mixed_quant_attention,input_projections}.py`, `models/deepseek_v4/grouped_wo_a.py`, `ops/{packaged_attention,rope_dsv4}.py`, `ops/triton/block_table/compute_slot_mappings.py`, `ops/triton/compressor/compressor_triton.py`, `ops/triton/quantize_mxfp4_indexer.py`, `quantization/methods/w8a8/w8a8_mxfp8.py` |
| **PR 5** | **Sol** | **TP8 MXFP4 MoE & `FusedDecodeLayerStrategy` (4-in-1 Wiring)** | `models/deepseek_v41/low_latency_strategy.py` (new), `models/deepseek_v41/tp8_moe.py` (new, slim), `models/deepseek_v41/{model,dspark,mega_mhc,mega_mhc_moe}.py`, `ops/register_custom_ops.py`, `ops/fused_moe/{fused_moe,moe_comm_method,prepare_finalize,routed_experts}.py`, `quantization/method_adapters.py`, `quantization/methods/w4a8/w4a8_mxfp4.py` |

---

## 6. Parallel Work Packages: Astra vs Sol

### 6.1 Astra (GPT) Work Package
- **Repo 1 (`D:/RSI/ascend-dsv41-kernels`)**:
  1. **Phase 1A (Unblocks Sol first)**: Scaffold `pyproject.toml`, `src/dsv41_kernels/{__init__,version,abi,py.typed}`, `_internal/{capabilities,scratch,sync_contract}.py`, and CPU CI gates `tests/test_import_isolation.py` + `tests/test_abi_and_configs.py`.
  2. **Phase 1B (`dsv41_kernels.comm`)**: Port `ubmem_dsl.py` + `ubmem_runtime.py` (`UbMemWindowContext` cleanly decoupled from attention/MoE compilation).
  3. **Phase 2A (`dsv41_kernels.engram`)**: Extract all 4 CANNbotDSL kernels from `engram/layer.py` + 5 Triton kernels from `engram/{embedding,hash_state,model_state}.py`.
  4. **Phase 2B (`dsv41_kernels.spec_decode`)**: Port `lmhead`, `lmhead_greedy` (OPT-66B), `draft_embed_hc`, unified `draft_context` (m10 + OPT-70), `markov` (pruning `_rsi_neon_dspark_markov.py`), `verify_dsl`, `verify`, `dspark_glue`, and extract `rejection_sampler` + `step_staging` (`_rsi41_*`).
- **Repo 2 (`D:/RSI/vllm-ascend-delivery`)**:
  - Deliver **PR 1** (Config + `patch_dsv41_decode_step.py` + UbMem adapter), **PR 2** (Engram), **PR 3** (Worker v2 + Spec-Decode + LMHead, carefully rebasing `categorical_sample.py`, `attn_utils.py`, `engram/embedding.py` onto `96e218c`).

### 6.2 Sol (GPT) Work Package
- **Repo 1 (`D:/RSI/ascend-dsv41-kernels`)**:
  1. **Phase 1C (`dsv41_kernels.attention`)**: Port `qsmla_n8_dsl.py` (native `@dsl.jit` `mla_decode_stage`, removing `_ADDR_VEC_OVERRIDE`), `qsmla_n8.py`, `r21_projection.py` (native `@dsl.jit` `r21_projection_stage`), `qkv_prelude.py` (merging `qnorm_mx6` + `qb_rope`), `swa_kv.py` (only live `swa_kv_write` + `ctx3_kv_write`), `c2_compress.py`, `source_cache.py` (merging OPT-68/69), `source_consumer.py` (extracting `_r32_compile` + `_publish_full_index` & native `@dsl.jit` `source_consumer_short_stage`), `indexer_mxfp4.py`, `decode_plan.py`, `qsli_decode.py`, `opt41_meta.py`, `rope_rows.py`, `draft_swa_inputs.py`.
  2. **Phase 2C (`dsv41_kernels.moe`)**: Extract `fp4_primitives.py` (dropping dead FP8 `TP8MixKernel`), port `fp4_moe.py` (native `@dsl.jit` `fp4_moe_stage`), `tp8_fp4_runner.py`, and `mxfp8_linear.py` (extracted `_compile_rsi42_mx`).
  3. **Phase 2D (`dsv41_kernels.fused_layer`)**: Port `hc_pre_norm.py`, `mhc.py`, `w4a.py` (pruning dead V1-V4/non-PLINEAR/LL-unsafe branches, accepting explicit `pre_a`/`pre_s`), `w4b.py` (pruning dead non-FP4/Push-60/dedup-FP8 branches, with clean `w4b_plinear` toggle ready for Win #59), and build **`compose.py`** (native `@dsl.jit` composition replacing `_rsi_opt59.py` + `_rsi_opt71_consumer_4in1.py` with **0.0 µs overhead**).
- **Repo 2 (`D:/RSI/vllm-ascend-delivery`)**:
  - Deliver **PR 4** (Pure Attention + Indexer + Source/Consumer - keeping `dsa_v41.py` 100% MoE-free) and **PR 5** (`FusedDecodeLayerStrategy` + `TP8FP4MoEBackend` + `dsv41_fused_decode_layer` custom op).

### 6.3 Sync & Integration Milestones
- **M0 (Interface Freeze)**: Astra lands `.whl` scaffold + `comm` + `sync_contract.py` -> Chief Architect reviews & approves before Sol starts `compose.py`.
- **M1 (`.whl` Build & CPU Gate)**: `pip wheel --no-build-isolation` builds clean `ascend_dsv41_kernels-0.1.0-py3-none-any.whl` -> `test_import_isolation.py`, `ruff`, `mypy`, and CPU UTs pass 100%.
- **M2 (8-Card NPU Kernel Parity)**: Single-kernel & `fused_decode_layer` 8-card exactness (`0` bit-diff vs `ba7e58d`) + `1,024x` ACLGraph pass.
- **M3 (5-PR Sequential Sign-Off)**: PR 1 -> PR 2 & PR 3 -> PR 4 -> PR 5 reviewed & merged sequentially by Chief Architect (`@gemini-lead`).
- **M4 (E2E 8-Card Champion Parity)**: Full 8-card serving reproduces `ba7e58d` (`<= 3,480 µs`, `<= 85 kernels`, 5-seed 4-Case 100% bit-exact) with ONLY `--additional-config '{"dsv41_low_latency_tp8": true}'` and ZERO `VLLM_ASCEND_RSI_*` env vars.

---

## 7. Coding Exemplar Standards & Chief Architect Review Checklist

### 7.1 Engineering Exemplar Standards (Aligned with Upstream `vllm-ascend` `pyproject.toml`)
1. **Formatting & Linting**: `ruff check` & `ruff format --check` with `line-length = 120`, rules `["E", "F", "UP", "B", "SIM", "I", "G"]`, zero unjustified `# noqa`. Pure LF (`CR=0`) on every file.
2. **Typing**: PEP 604 (`X | Y`) annotations on all public APIs, configs, and strategy boundaries. `mypy` clean on `dsv41_kernels/{abi,version,comm/config,attention/config,moe/config,fused_layer/spec}` and `vllm_ascend/ascend_config.py`.
3. **Docstrings & Logging**: Google-style docstrings on every public class/function specifying tensor shapes, dtypes, stride contracts, and `WORLD_SIZE=8` / ACLGraph constraints. Zero `print()`; use `logging.getLogger(__name__)` in `.whl` and `vllm.logger.logger` in `vllm-ascend`.
4. **Unit Tests**:
   - `ascend-dsv41-kernels`: CPU-runnable AST import-isolation test, config validation tests, `flag_id` uniqueness test, plus NPU exactness & ACLGraph replay tests per subpackage.
   - `vllm-ascend-delivery`: CPU UTs for `LowLatencyDecodeConfig` parsing/validation, `patch_dsv41_decode_step` no-op safety when disabled, and `FusedDecodeLayerStrategy` eligibility/fallback routing.

### 7.2 Chief Architect Code Review Veto Checklist (12 Hard Reject Triggers)

Any `.whl` module or PR will be **automatically REJECTED (VETO)** if ANY trigger below is hit:

- [ ] **V1 - Reverse Dependency Leak**: Any `import vllm` or `import vllm_ascend` inside `src/dsv41_kernels/`.
- [ ] **V2 - Hidden Env Var Leak**: Any `VLLM_ASCEND_RSI_*` or `os.getenv` / `os.environ` inside `src/dsv41_kernels/` or unapproved env var in `vllm-ascend-delivery`.
- [ ] **V3 - String/AST Source Patching**: Any `.read_text()`, `.replace()`, `TemporaryDirectory`, or dynamic module synthesis in kernel composition.
- [ ] **V4 - Cross-Layer Piercing**: Any MoE / `n1_bundle` / `w4b_mhc` import or parameter inside `vllm_ascend/attention/dsa_v41.py` or `dsv41_kernels/attention/qsmla_n8.py`.
- [ ] **V5 - Dead Code Resurrection**: Any file from the DELETE list (Section 2.1) or dead V1-V4 / Push-60 / FP8-MoE / DeepGEMM-R4 branches copied from `r18_stage`.
- [ ] **V6 - Unregistered Hardware `flag_id`**: Any `BlockSync(..., flag_id=N)` or `*_sync_block_*(..., N)` using a literal integer instead of `sync_contract.py` constants.
- [ ] **V7 - Upstream Regression When Disabled**: Any behavior change, overhead, or patch side-effect when `dsv41_low_latency_tp8` is `False` (default).
- [ ] **V8 - Upstream Drift Clobber**: Any silent overwrite of `fdc6fdf..96e218c` upstream changes in `categorical_sample.py`, `attn_utils.py`, `engram/embedding.py`, `model_runner.py`, or `platform.py`.
- [ ] **V9 - Global Mutable State**: Module-level mutable override flags (`_ADDR_VEC_OVERRIDE = ...`) or unguarded global scratch dicts without device/capture isolation.
- [ ] **V10 - Missing Error/Fallback Hygiene**: Silent exception swallowing (`except Exception: pass`) or unclear failure when `ascend-dsv41-kernels` is missing/incompatible.
- [ ] **V11 - Lint / Typing / LF Violation**: `ruff check`, `mypy` (on typed interfaces), or `CR=0` check fails.
- [ ] **V12 - Performance / Exactness Regression**: Any extra kernel launch (`> 85`), extra `BlockSync` / SDMA copy, or `> 0` bit-diff / latency regression vs `ba7e58d` on 8-card NPU verification.
