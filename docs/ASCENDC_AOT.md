# Standalone AscendC kernels and stream quotas

The library targets dav-3510. The source baseline for the comparisons is
`ebcaa04` and the TP8 serving overlay uses `bfbb085`. Build on an Ascend host
with the matching CANN environment loaded. The tested toolchain on PoD .68
was CANN 9.3.0.P253, Linux aarch64.

## Grid24 optimized distribution

The current 24 units already contain the DDR and Group 1/2 changes. The
Makefile adds `-fomit-frame-pointer -fno-exceptions -fno-math-errno`. The
earlier measurements and raw DSL export instructions below describe the
input baseline. See the supplied `ACCEPTANCE.md` for the interleaved test.
Always start optimization with the original, unoptimized grid24 units.

## Build and load

```sh
make -C ascendc -j8 check install
export PYTHONPATH="$PWD/src:$PYTHONPATH"
python3 tests/npu/aot_only.py
```

The default install directory is `src/dsv41_kernels`. For a different package
tree set `DESTDIR=/path/to/dsv41_kernels`. Restart the process after installing
or replacing the library. Load it before graph capture. The library lookup and
program handles are cached. Keep the same stream quota through warmup, capture
and replay. All eight ranks must agree on collective layout and launch order.

The build consumes the checked-in `.asc` units and Makefile. It uses
`bisheng -fPIC --npu-arch=dav-3510 -O3 -x asc` and a shared link. It needs no
Python, CannBotDSL headers or CannBotDSL runtime. The NPU runtime is still
required. The device units contain local inline helpers from lowering. Their
names do not imply a runtime dependency. `make check` checks dynamic symbols,
ELF dependencies and the counts of launch and ABI functions.

| Operation | Compiled AIC counts | Specialization |
| --- | --- | --- |
| Draft MIX | 28, 32, 36 | T=5 |
| Target MIX | 28, 32, 36 | T=6 plain, aux, greedy, aux + greedy |
| Target Track F | 28, 32, 36 | Head and boundary tail, four prefetch chunks |
| Draft Track F | 28, 32, 36 | T=5, SWA, stride 32, boundary tail, including three layers |

The 24 entries in [the C header](../ascendc/dsv41_ascendc_aot.h) each have
a `_v1` launch function and a `_v1_abi` function returning JSON with dtype,
shape, stride and scalar types. A tensor passes its data pointer, followed by
the dynamic sizes and dynamic element strides in axis order. The last
parameter is the native stream. The caller owns all device allocations through
stream completion. Launches are asynchronous. C callers must check residency
and argument layout themselves.

[The Python binding](../src/dsv41_kernels/_internal/ascendc.py) checks dtype,
rank, device, shape, stride and stream quota. Missing libraries select the
original compiler. Missing symbols and incompatible arguments raise errors.
Only exact matches in `track_f_variants()` use the 34-column group ABI.
Other specializations and single-layer kernels can still require the DSL.
Package dependencies and the full TP8 compatibility probe cover those paths.

Regenerate the sources only when lowering or the tensor contract changes.
This development step uses CannBotDSL in a fresh compiler cache.

```sh
(cd ascendc && PYTHONPATH="../src:${PYTHONPATH:-}" python3 export.py)
mkdir -p build
python3 ascendc/audit.py > build/grid-audit.tsv
python3 -m pytest -q
```

## Grid audit

The [inventory script](../ascendc/audit.py) reports candidate DSL and Triton
launches, scheduling sites, synchronization operations and the physical launch
inside each generated unit. It checks that the C symbol and launch agree.
Review barrier placement and logical work coverage separately. Independent
Triton programs, tensor extents, byte alignment, TP degree and hardware lanes
have different meanings even when they share a constant.

| Path | Scheduling contract |
| --- | --- |
| MIX, ordinary LMHead, greedy | 127 logical vocabulary tiles of 128 columns cover 16,160 logits. Issue 5/4/4 waves on 28/32/36 AICs. Keep the padded last tile and bound the stores. The six-row RMS has 60 vector jobs. On 56 AIVs lanes 0–3 keep the second tile and scale until the common barrier. |
| Engram HC | The 40 + 24 logical vector jobs share 56, 64 or 72 workers. On 56, eight workers execute a second job. |
| Verify and UbMem | Wide gather agrees on 56/64/72 AIVs across TP8, giving 7/8/9 workers per peer. DMA chunks retain alignment. The narrow and tagged protocols retain their own 40 and 48 lanes. |
| Markov | Preserve 32 logical 512-column stripes and the reduction order. On 28, four workers also process owners 28–31. Discard the first 224 overlapping cache writes of the last stripe. |
| Draft context and MXFP8 | The 1,536-column projection uses 24 × 64 on a 28-core stream and 32 × 48 otherwise. Preserve 640-wide K steps. A 64-column stripe uses one L0B buffer. TP8 gather uses all 48 lanes of the smaller launch. |
| Sparse MLA | `qsmla_n8_dsl.py` derives resident blocks from workspace bytes. Keep two FD slots and 65,792 bytes per resident AIC. Metadata capacity stays FA[36][9], FD[72][8], FD base 324 and count word 900. The 28-core T=6 plan shares two adjacent FA boundaries at workers 4 and 13. It preserves all logical FD offsets and the softmax merge order. |
| Standalone source consumer | Each pair of rows shares a team of `floor(AIC / ceil(rows / 2))` workers. Each worker visits strided 128-key tiles, then participates in score publication. The C1 and C2 ordered TopK code keeps the original tie order. |
| Independent launches | Engram WKV uses 25 Cube jobs of 128 columns each. Engram post, DSpark collapse and standalone wide quantization use up to 60 independent vector jobs. A second wave is legal here because those jobs do not wait on another block. HC and MHC fit in 43 AIVs. |
| Integrated source and projection | Source cache publication, indexed QKV, C2 compression and full R21 source consumption still use 32 Cube pairs. Bind the fixed grid before launch. The pure projection in C2 is independent. |
| Track F | The 34-column descriptor selects the actual stream grid for head, boundary tail and Draft 3L. Choose the stream limit before building metadata and allocating workspace. Keep it unchanged during capture and replay. |

### Track F scheduling

The packed R21 projection keeps 16 × 2 ordered K partitions. Each logical
owner consumes 112 QKV columns, 128 Q-B columns, 32 WO-A columns and 160
WO-B columns. For 28/56 the first four Cube pairs consume a second stripe.
They reload it after the initial L1 use. For 36/72 the last four workers
skip the 32-stripe work and participate in the collective fences. The MLA
workspace scales with the resident grid. Its address table remains contiguous.

W4A still stores 32 partial reduction records. The seven peer controls use
odd lanes on the seven Cube pairs ending at the epoch owner. Each notifies
one peer given by rank XOR a distance from 1 through 7.

| AIC/AIV | Epoch AIV | Sinkhorn AIVs | Standalone FP4 metadata AIV |
| --- | --- | --- | --- |
| 28/56 | 49 | 51, 53, 55 | 55 |
| 32/64 | 57 | 59, 61, 63 | 60 |
| 36/72 | 57 | 59, 61, 63 | 60 |

The standalone metadata lane is used only by the ungated route. Track F
already has its gate results. The MoE split-K partition retains the original
sum order. Each of 16 down-projection output tiles needs four independent
partials. Their linear indices run from 0 through 63. All supported strides
are multiples of four, so each Cube reuses its activation subset across jobs.
Each lane signals exactly once for the first 2560 columns. W4B uses 40 data
lanes, one epoch lane, three row-pair lanes and seven peer lanes. The local
six-row epilogue covers all 60 tasks even when only 56 AIVs are resident.

The 32/64 Track F sources retain the specialized Round 1 schedule. A full
export preserves those three checked-in units. For experiments, explicitly
lower a generic version into a separate directory, e.g.
`cd ascendc && python3 export.py --only track_f_head --out build/experimental`.
The default Makefile always builds the exact 24 checked-in units.

## Reproduce the checks

Use isolated NPU devices, a free rendezvous port and a TP8 network interface
configured for HCCL and Gloo. Set `ROUND1_SO` to the absolute path of the
frozen Round 1 library. Omitting `--gold-library` selects a local 32-core
DSL reference. Run the reference on hardware with at least
32/64 cores. Add 36 to the quota list only on a verified 36/72 device.

```sh
mkdir -p build
git show ebcaa04:src/dsv41_kernels/spec_decode/lmhead_mix.py > build/lmhead_ref.py
git show ebcaa04:src/dsv41_kernels/spec_decode/markov.py > build/markov_ref.py
TRITON_INTERPRET=1 python3 tests/npu/grid_mla.py --plans-only
python3 tests/npu/aot_mix.py --reference build/lmhead_ref.py --cores 28 32
python3 tests/npu/grid_local.py --cores 32 28
python3 tests/npu/grid_mla.py --cores 32 28
python3 tests/npu/grid_consumer.py --cores 32 28
torchrun --standalone --nproc_per_node=8 tests/npu/grid_collectives.py
torchrun --standalone --nproc_per_node=8 tests/npu/grid_context.py
torchrun --standalone --nproc_per_node=8 tests/npu/grid_markov.py --reference build/markov_ref.py
torchrun --standalone --nproc_per_node=8 tests/npu/aot_track_f.py --grids 32 28 --gold-library "$ROUND1_SO"
torchrun --standalone --nproc_per_node=8 tests/npu/grid_fp4.py --grids 32 28
```

## Round 2 Track F measurements on PoD .68

The tests ran on eight Ascend950DT_9582 devices. Each device reports 32 Cube
and 64 vector cores. Each rank set and read back the quota on its capture
stream before building the plan. Reference and candidate used the same
fixture tensors and restored the input state before replay. The frozen
Round 1 library had SHA-256
`e283993d27bf5f8a6c7437c6b2dec986896570b0c3715dfa1b9111336ba41541`.

Each cell is the median of five batches of 40 graph replays in microseconds
per three-layer call. Each batch takes the longest synchronized time across
the eight ranks. The first 28/56 version assigned two 320-column jobs to
each logical owner. The final version schedules all 64 jobs independently.

| Track F | Round 1 reference 32/64 | Final 32/64 | Initial 28/56 | Final 28/56 |
| --- | ---: | ---: | ---: | ---: |
| Target Head | 233.86 | 233.60 | 314.60 | 300.12 |
| Target Tail | 231.08 | 232.71 | 312.48 | 298.67 |
| Draft 3L | 189.80 | 188.43 | 243.69 | 239.70 |

All comparisons had zero byte differences across TP8. The final checks
include live boundary residuals, mutable KV pages, attention, QKV outputs,
route IDs, probabilities, unique expert count, down partials and shared
expert output. One- and two-layer chains passed additional short replays.
Standalone FP4 swept 31 target and 13 draft expert counts. Standalone W4B
ran eight times per configuration. Native 36/72 has offline build, ABI,
task coverage and synchronization inventory checks only. It requires a
36/72 device for a numerical or latency result.

These are synthetic Track F groups. The serving measurements further below
belong to Round 1. The integrated source paths retain their residency checks.
This release uses the 34-column group ABI and requires the matching package.

## Round 1 measurements on PoD .68

Each of eight Ascend950DT_9582 devices reported 32 Cube and 64 vector cores.
The 28/56 tests used the stream limit on this device. Physical 36/72 execution
and a complete 28/56 TP8 decode remain unverified.

MIX numbers below are synchronized wall time in microseconds per call, median
of five batches of 100. Each cell gives eager / graph replay. The reference
is the original DSL on 32/64. All five MIX variants matched byte for byte in
eager and replay, including live auxiliary and greedy outputs.

| Variant | DSL 32 | AOT 28 | AOT 32 |
| --- | --- | --- | --- |
| Target T=6 | 88.96 / 69.38 | 65.88 / 70.34 | 64.90 / 69.30 |
| Target T=6 aux | 110.40 / 69.68 | 66.92 / 71.15 | 66.03 / 69.42 |
| Target T=6 greedy | 92.77 / 70.58 | 70.66 / 75.07 | 66.43 / 70.46 |
| Target T=6 aux + greedy | 118.59 / 71.61 | 71.73 / 75.91 | 68.16 / 71.33 |
| Draft T=5 | 86.97 / 69.61 | 65.76 / 70.10 | 65.44 / 69.43 |

Target aux saves 44.37 µs on an eager call at 32/64. Its measured graph replay
difference is 0.26 µs. Graph capture already removes the repeated Python
dispatch. Count a serving speedup only from a matched end-to-end measurement.

The three-layer synthetic TP8 fixtures compare the original DSL with the AOT
entry on identical inputs. The residuals, boundary state and mutable KV pages
matched in eager execution and graph replay across all ranks. The times below
are rank-zero graph replay medians in microseconds over five batches of 40.

| Track F fixture | DSL 32 | AOT 32 |
| --- | --- | --- |
| Target head | 228.06 | 229.50 |
| Target tail | 228.09 | 226.97 |
| Draft 3L | 188.99 | 188.83 |

The five-chunk head experiment measured 227.92 µs against 228.06 µs for four
chunks on the DSL. This sample provides little evidence for changing the default.

The quota tests also compare bytes after warmup and replay. The Markov test
starts with the original 32-core implementation and forces winners on the
last four stripes. The MLA interpreter test expands shared intervals and
checks the FD section verbatim across 231 combinations. The device test
checks the single and combined five-plan builders and the attention output.

| Operation | 32/64 replay µs | 28/56 replay µs |
| --- | --- | --- |
| TP8 Markov sharded | 39.81 | 53.90 |
| TP8 Draft context with FC | 29.33 | 29.72 |
| N8 C1 at position 4090, including the five plans | 19.68 | 21.02 |
| N8 C2 at position 4090, including the five plans | 19.98 | 21.21 |
| C1 standalone TopK, 1,920 keys | 16.17 | 16.40 |
| C2 standalone TopK, 1,920 keys | 15.96 | 16.54 |
| TP8 AllGather, 6 × 16,160 | 29.79 | 28.88 |
| Engram gate with post | 15.77 | 17.99 |

### TP8 serving acceptance

PoD .68 ran the `bfbb085` low-latency backend in a separate checkout. The
server requested FULL graphs and the backend selected FULL_DECODE_ONLY.
The workload and streaming formulas came from `deploy_refactored_pod68.py`.
The wrapper bound the service to loopback, used its own source overlay, and
stopped only the process it launched. All Python sources in the final overlay
matched the source bundle by SHA-256.

At temperature zero the five G hashes were all `e2af1960dd82`, O was
`d61639b8e7bf`, and CROSS650 was `3502d7e240c9`. These are content hashes.
The tensor-level comparisons above independently check the live output bytes.

The streaming run used temperature 1, top-p 1, a 4,096-token limit and seeds
101, 202, 303, 404 and 505. E[L] is completion tokens per streamed content
chunk in this harness. Step time is the time between the first and last
content chunks divided by the number of intervals. Each case averages five
runs. All cases have equal weight in the summary.

| Case | E[L] | Step ms | Decode tokens/s |
| --- | ---: | ---: | ---: |
| 1 | 5.026175 | 3.5033 | 1437.08 |
| 2 | 4.425748 | 3.5071 | 1263.70 |
| 3 | 4.654966 | 3.5624 | 1308.16 |
| 4 | 4.495116 | 3.5459 | 1269.94 |
| Mean | 4.650501 | 3.5297 | 1319.72 |

Case 1 clears 5.026. The mean misses both the 5.026 threshold and the
3.44–3.46 ms target. In three separate TP8 runs the four-case mean step was
3.526, 3.539 and 3.530 ms. Only the last run used the final source snapshot.

Rank-zero profiling counted kernels between consecutive Markov launches.
All 38 interior windows contained 49 kernels each. The first had 62,
including separate metadata operations in place of the fused OPT-41 kernel.
The last had 52, including two KV zeroing operations and a write. The median
passes the 49-kernel gate. The maximum exceeds 49.

All interior windows executed the AOT entry points six times for head,
twice for tail and once each for Draft 3L, T=6 aux and T=5. Summing the
per-position medians gives 2,909.32 µs for Track F and 97.35 µs for both
MIX calls out of 3,594.60 µs total. These are profiled device durations.
The serving times in the table come from the separate unprofiled stream.
