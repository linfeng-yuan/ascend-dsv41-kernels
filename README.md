# Ascend DeepSeek-V4.1 kernels

`ascend-dsv41-kernels` provides the `dsv41_kernels` Python package. Its reference
is the Ascend 950DT TP8 decode path at `ba7e58d`. See [the architecture and ABI](docs/ARCHITECTURE_RFC.md).

For standalone MIX LMHead and Track F builds, see the [AscendC build, grid coverage
and device checks](docs/ASCENDC_AOT.md).

## Build and check

Use Python 3.10 or newer. For CPU inspection use a clean virtual environment.

```sh
python -m pip install build pytest ruff mypy
python -m build --wheel
python -m pip install --no-deps dist/ascend_dsv41_kernels-0.1.2-py3-none-any.whl
python -I -c "import dsv41_kernels as k; print(k.check_compatibility())"
python -m pytest tests
ruff check src tests
ruff format --check src tests
```

With CPU PyTorch installed, run `python -m mypy` for the six RFC 7.1 interface
files. A separate suite runs the actual Triton kernels on host tensors. It
checks weight packing, history, hash and lookup equivalence, staging, HC glue
and both greedy and stochastic rejection sampling. Start a fresh process with the Triton interpreter enabled.
The Windows validation environment used Triton 3.5.1 and NumPy 2.3.5.

```sh
TRITON_INTERPRET=1 python -m pytest -q tests/cpu_tensor_checks.py
```

## Device setup

Install the matching torch, torch-npu, Triton and CANNbotDSL distributions from
your Ascend environment. Probe with `check_compatibility(device)` before use.
The host owns process groups, model parameters, sampling policy and graph lifetime.
Use the same local eight-rank order and collective sequence on every rank. Create
one `comm.UbMemWindowContext` outside capture, warm all selected specializations,
then bind graph-stable tensors. Retain all workspaces until every graph using
them is retired. Drain ranks before calling `close()` and retiring the group.

`moe.TP8FP4MoERunner.run_local` consumes the same packed routed planes as
decode and accepts any positive number of BF16 rows with caller-supplied
expert IDs and probabilities. It returns a rank-local BF16 routed partial.
The host can add its local shared expert output before the TP reduction.
During capture, pass the graph's token and retain its runner.

CPU checks cover packaging, interfaces and invariants. Device compilation,
bitwise equivalence, replay and eight-rank timing require separate NPU acceptance.
On a dedicated, preselected group of eight visible 950DT devices, the opt-in
test below captures AllReduce, tagged AllGather, Engram lookback and target
staging. It checks 17 replays against host values and never runs during pytest
discovery. Model-wide accuracy and latency need the host integration.

```sh
torchrun --standalone --nproc-per-node=8 tests/npu/aclgraph_parity.py
```
