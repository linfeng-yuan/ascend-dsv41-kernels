# RSI-R2 · 24 入口 AscendC 调优合流验收

2026-12-23，PoD .68，8 × Ascend950DT_9582，Linux aarch64，dav-3510。交付路径为独立的 `/work/astra_grid24_opt/`。所有时间均为合成三层组的八卡图回放时间，不能直接换算成整模型每步时延。

## 二进制与复现

- 调优版 SHA-256 为 `9a95595303a417641be2e825ece729e9e858722f0bf82f033e5e6e6d76c23757`。
- 对照库来自原始 `rsi-r2-grid.zip`，SHA-256 为 `c594efb613066ddc62f2dc76ef63bde88b2c8ad3f4a268294385f4d5b831419d`。
- 原始 24 单元按 `w3_ddr_g1g2` 设置处理。第二组 UbMem 的结束判断在 32 核使用标量变量，在 28 和 36 核使用循环索引。随包的 `optimize_asc.py` 支持两种形式，同时验证 65536 字节的对端步长及两组各命中一次。不要对已调优的单元重复执行优化脚本。
- `bisheng` 启用 `-O3 -fomit-frame-pointer -fno-exceptions -fno-math-errno`。原始库 73 条循环未展开告警，交付库 0 条编译告警。C11、C++17 头文件检查通过。ELF 含 24 个启动函数和 24 个 ABI 查询函数，`readelf -d` 及 `nm -D` 未发现 CannBotDSL 依赖。仍需目标平台 CANN 运行时。
- 15 个 MIX、9 个 Track F 的启动网格均已核验，原始入口及 ABI 定义保持一致。设备上限为 32/64，36/72 只完成离线检查。此轮新增实测范围为 Track F 的 32/64 和 28/56。

## 交错实测

每组按相同配额的未调优库 A 与调优库 B 对照。每两轮交替 AB 和 BA，共 12 对，每次计时 100 次图回放。每批计时前恢复可变输入和 KV 页，按八卡最慢 rank 的同步耗时折算为 µs/组三层。表中两列时延取各自中位数，节省列取未舍入的两列中位数之差，配对列取逐对差值的中位数。

| AIC/AIV | Track F | A µs | B µs | 节省 µs | 配对 µs | B 更快 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32/64 | Head | 229.841 | 225.068 | 4.773 | 4.770 | 12/12 |
| 32/64 | Tail | 228.647 | 221.164 | 7.482 | 7.447 | 12/12 |
| 32/64 | Draft 3L | 185.597 | 184.447 | 1.149 | 1.191 | 11/12 |
| 28/56 | Head | 295.854 | 294.816 | 1.038 | 0.963 | 12/12 |
| 28/56 | Tail | 294.871 | 292.196 | 2.676 | 2.713 | 12/12 |
| 28/56 | Draft 3L | 235.789 | 235.326 | 0.463 | 0.668 | 9/12 |

六组均为零字节差异。每个变体以同一份 32 核基准输出为参考，检查首次提交、首次图回放、10 次预热及每批连续回放后的有效输出。检查范围包括边界状态、残差、KV 页、注意力、QKV 投影、专家路由及下投影部分和。完整各批数据见 `results/ab.log`。28/56 Draft 的收益较小，有 3 对未跑赢。

## 使用说明

本包保留 34 列描述符。请配套使用同包绑定和动态库。独立源码已含全部调优后的单元，可直接构建。

```sh
sha256sum -c SHA256SUMS
mkdir -p grid24-opt
tar -xzf source.tar.gz -C grid24-opt
install -m755 libdsv41_ascendc_aot.so grid24-opt/src/dsv41_kernels/
cd grid24-opt
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
# 在已配置工具链的 Ascend 主机上独立重编
env -u PYTHONPATH make -C ascendc -j8 check install
# 在已配置 TP8 网络的空闲八卡环境比对原始 24 入口库
torchrun --standalone --nproc_per_node=8 tests/npu/aot_track_f.py \
  --gold-library "$BASELINE_GRID24_SO" --interleave --grids 32 28 --samples 12 --replays 100
```

若从上一版的原始 24 单元目录生成调优源码，执行 `python3 ascendc/optimize_asc.py "$RAW_GRID24" "$NEW_DIR" --dsb ddr`。合流后未重新跑 Serving E2E，未触碰并行线的 M1 实现。
