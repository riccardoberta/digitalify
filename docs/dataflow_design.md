# Dataflow architecture

How digitalify maps a quantised network onto hardware. The generated design is a
streaming dataflow pipeline in plain VHDL-2008, with no vendor primitives or IP.
Every design is bit-exact: the VHDL matches the integer reference model in
simulation, and the reference model matches QONNX.

## 1. Streams

Every tensor travels as a **stream of beats**.

* A tensor has a stream shape `(H, W, C)`.  One beat carries one pixel, with its
  `C` elements packed as element `c` at `data((c+1)*B-1 downto c*B)`.  Beats come
  in raster order: row by row, left to right.
* A vector is the case `(1, 1, N)`: one beat per vector.
* ONNX tensors are NCHW.  The importer maps a 3-D activation `(C, H, W)` to the
  stream `(H, W, C)`.  It permutes the weights of a `Flatten → MatMul`, so the
  hardware flattens in HWC order while the maths stays identical.
* A network input of rank 3 is streamed as an image when it feeds a
  convolution or pooling layer, possibly through elementwise stages.
  Otherwise it is flattened to one vector beat.

The bus width is `C × bits`, fixed per tensor.  Within one beat, channel
parallelism is total; folding (section 5) happens inside the compute units,
not on the bus.

## 2. Handshake

Every stage, and the top level, has the same ports:

```
clk, rst
in_valid,  in_ready,  in_data      -- upstream
out_valid, out_ready, out_data     -- downstream
```

A beat moves when `valid = '1'` and `ready = '1'` on the same rising edge, under
AXI4-Stream rules:

* a source never waits for `ready` before asserting `valid`;
* once `valid` is asserted, it and the data are held until the transfer.

The handshake maps directly onto AXI4-Stream (`tvalid` / `tready` / `tdata`) and
Intel Avalon-ST.

### Stage structure: core + skid buffer

```
            ce                     ┌───────────────┐
in ──► [ stage core ] core_valid ─►│  skid buffer  │──► out
            ▲          core_data   │ (2 registers) │
            └────────── ce ◄───────┤ in_ready (reg)│◄── out_ready
                                   └───────────────┘
```

* The **core** holds the logic and registers, and advances only when `ce = '1'`.
  With `ce = '0'` it freezes completely.  Its output register (`core_valid`,
  `core_data`) is consumed on every `ce = '1'` edge.
* **`ce` is the skid buffer's `in_ready`**, which is a register output.  So no
  stage has a combinational path from `out_ready` to `in_ready`, and the
  timing of a deep network does not degrade.
* A core accepts input with `in_ready = ce and <core can accept>`.  The second
  term comes from the core's own state registers.
* Pipeline registers inside a core use the same `ce`, so every register stalls
  together.

The skid buffer is a shared entity, `<net>_skid`.

## 3. Stages and ONNX lowering

Each ONNX pattern is lowered into a chain of small stages, each simple and
testable on its own.

| Stage | Function | Rate |
|---|---|---|
| `linear` | `y = requant(relu(W·x + b))` per beat (matrix-vector unit) | 1 beat/clock when fully parallel; folded: 1 beat per `NF·SF` clocks |
| `relu` | `max(0, x)` per element | 1/clock |
| `pad` | inserts border pixels with a constant value | emits `Hp·Wp` beats per `H·W` input beats |
| `crop` | passes the pixels inside a rectangle, drops the others | 1 input beat/clock |
| `swg` | sliding window generator: line buffers + window registers; emits a `KH·KW·C` window beat per output position (stride and dilation applied) | 1 input beat/clock |
| `pool` | per-channel max or sum over a window beat, as a balanced tree | 1/clock |
| `global_pool` | per-channel sum over all `H·W` beats → one beat | 1 input beat/clock |
| `flatten` | collects `H·W` beats into one `(1, 1, H·W·C)` beat | 1 input beat/clock |
| `unflatten` | emits one vector beat as `H·W` pixel beats (reordered by wiring) | 1 output beat/clock |
| `upsample` | every pixel becomes an `SH × SW` block: copies (`nearest`), the pixel then zeros (`zeros`), or slices of the beat (`shuffle`); rows after the first of a block are replayed from a line buffer | 1 output beat/clock |
| `lut` | elementwise table lookup | 1/clock |
| `requant` | elementwise `clip(round(x·m / 2^n))` | 1/clock |
| `add` | `acc = Σ_k m_k[c]·x_k[c]`, `[ReLU]`, requantisation | 1 beat/clock from every input |
| `concat` | input beats side by side (channel axis) | 1 beat/clock from every input |
| `fifo` | first-in first-out buffer | 1/clock |
| `lstm` | one LSTM time step per beat: a `linear` gate unit on `[x, h]`, tables, cell update; keeps `h`, `c` | 1 beat per step (`latency of the gate unit + 6` clocks) |
| `attention` | multi-head self-attention of the `T` beats (Q, K, V) of an inference, held in one of two banks; per query and head: scores, fixed-point softmax, weighted sum of V | `T·(H·(3T + K·T + Q + 1) + 1) + 1` clocks per inference |
| `layernorm` | per beat: Σx, Σx², integer square root, reciprocal, then `R(A·((u·r) >> ZS) + B)` per element | `3n + R + Q + 2` clocks per beat |

* **Conv** (any kernel, stride, dilation, padding, groups): `[pad] → swg →
  linear`.  The window beat order is `(kh, kw, c)`, and the weights are
  reshaped to `(C_out, KH·KW·C_in)` in that order.  Grouped and depthwise
  convolutions use a block-diagonal weight matrix, whose zero weights are
  constant-folded away in fully parallel stages.  A 1×1 convolution with stride
  1 and no padding is a bare `linear` on the pixel stream.
* **Dilation** `(DH, DW)`: the window spans `EH = (KH−1)·DH + 1` rows and
  `EW = (KW−1)·DW + 1` columns.  The `swg` keeps `EH−1` line buffers and `EW`
  columns of window registers, and the window beat takes every `DH`-th row and
  `DW`-th column of them.  A causal 1-D convolution (a TCN) is a dilated one
  with all its padding, `(K−1)·D` beats, at the start of the sequence.
* **ConvTranspose** with kernel = stride and no padding (the U-Net "up-conv")
  produces, from every input pixel, a block of `SH × SW` output pixels that
  depends on that pixel only.  One `linear` stage on the input pixels computes
  the whole block, `SH·SW·C_out` outputs in `(dy, dx, c)` order (bias, BatchNorm
  and requantisation repeated per block position), and `upsample` (`shuffle`)
  spreads it.  Any other kernel, stride, padding or `output_padding` becomes
  `upsample` (`zeros`: zero insertion) `→ pad (K−1−P) → swg → linear` with the
  flipped kernel; the convolution then multiplies the inserted zeros too.
* **Resize / Upsample**, nearest neighbour by integer factors, becomes
  `upsample` (`nearest`).  The coordinate transformation and rounding modes
  are checked to repeat every pixel exactly `S` times.
* **Reshape** of a vector into an image that image layers read (the decoder
  of an autoencoder) becomes `unflatten`.
* **QuantLSTMCell** (Brevitas `QuantLSTM`) becomes `lstm`.  The sequence
  `(T, C)` is streamed as `T` beats of `C` elements (ONNX order already, the
  graph's layout `"tc"`).  The gate unit's rows are the four gates (three with
  CIFG) of every hidden unit over the columns `[x, h]`; the x and h columns
  are scaled to a common unit per row.  A gate is `Q(act(Q_acc(u·S + b)))`,
  monotone in the integer sum `S`: either the accumulator code by a
  fixed-point factor and a table per gate, when that agrees with the exact
  rounding on every reachable `S` (compared through the thresholds of both),
  or thresholds on `S` composed with the activation table.  The products
  `f·c`, `i·g`, `o·tanh(c)` are requantised by factors checked on every
  reachable product.  A `Gather` of one time step becomes a `crop`.
* **MatMul on a sequence** `(T, C)` applies the weights to every time step:
  a `linear` stage on the `T` beats (a 1×1 convolution).  A `Transpose` that
  only moves axes of size 1 (Brevitas' `(1, T, C)` ↔ `(T, 1, C)`) is a
  reshape.
* **Multi-head self-attention** (`digitalify/frontend/attention.py`).  Every
  `Softmax` must read `MatMul(Q, K)` and feed `Quant → MatMul(·, V)`; Q, K and
  V go back, through layout ops, scalar `Div` / `Mul` and one `Quant` each, to
  one projection tensor `Z` (self-attention).  The layout ops are executed on
  an array of indices of `Z`, which gives, for every head `h` and element `c`,
  the feature of `Z` that Q, K and V read, and checks that rows are tokens;
  likewise the output's layout ops give the head element of every output
  feature.  The subgraph is rewritten as `Z → Mul(per-feature factor) →
  Quant(per-feature scale) → MultiHeadAttention`, so the projection's
  `linear` stage absorbs the `1/sqrt(dh)` and the three quantisers.  The
  `attention` stage computes, per query `i` and head `h`, the integer scores
  `S_j`, `d_j = max S - S_j`, `E_j = expo(d_j)` (a product of table entries,
  one per 8-bit chunk of `d`), `R = N // ΣE` and the codes
  `R_mode(E_j·R / 2^(FE+G))`, then `Σ_j P_j·v_j`.  The output is that
  accumulator (scale `s_p·s_v`); the `Quant` before the output projection
  becomes a `requant` stage.
* **LayerNormalization → Quant** becomes `layernorm`: with `u_i = n·x_i - Σx`
  and `W = n·Σx² - (Σx)²`, the normalised value is `u_i / sqrt(W + ε·n²/s_x²)`;
  the stage computes `r ≈ 2^RB / sqrt(W + E)` with an integer square root and
  a division, then `R_mode(A_i·((u_i·r) >> ZS) + B_i)`.
* **ReduceMean** over the time axis becomes `global_pool` (scale `/ T`).
* Softmax and layer norm are irrational: `digitalify/fixedpoint.py` sizes
  every fixed-point width so that the value before rounding is within
  `2^-30` LSB of the real one (the bounds are in its docstrings), and `verify`
  executes such models in float64.
* **Slice** of the spatial axes with step 1 becomes a `crop`: the "chomp"
  with which PyTorch TCNs drop the tail of a symmetrically padded convolution,
  or the last time step of a sequence before the classifier.
* **MaxPool / AveragePool**: `[pad] → swg → pool`.  MaxPool pads with the
  smallest value of the input type.  AveragePool becomes a window sum whose
  scale is divided by `KH·KW`; padding is not supported, since
  `count_include_pad` would change the divisor per position.
* **GlobalAveragePool**: `global_pool`, with the scale divided by `H·W`.
* **BatchNormalization** and per-channel `Mul` / `Add` by constants directly
  after a Conv / MatMul / Gemm are folded into the `linear` stage.  They change
  the accumulator scale and the bias, and a negative factor flips the sign of
  that channel's weights.  Non-integer biases keep `F` fractional bits.
* **Activations other than ReLU** (Sigmoid, Tanh, Clip / HardTanh, LeakyRelu,
  HardSigmoid, Elu, ...), and any chain of elementwise ops ending in a `Quant`,
  become a `lut`.  The table comes from running that ONNX sub-graph with qonnx
  on every possible input value, so it matches QONNX by construction.  The
  input range must be small: at most 4096 values per channel.
* **Quant** on an already quantised tensor becomes a `requant` stage.
* **Flatten** of a spatial tensor becomes a `flatten` stage plus the column
  permutation of the following weights.  On a `(1, 1, C)` tensor it is a no-op.
* **Add** of two tensors: per channel, the input scales are written as integer
  multiples of a common step (`s_k = m_k · u`), so `Σ m_k · q_k` is exact with
  scale `u`.  A following `[Relu] Quant` is fused as in `linear`.  Factors of
  more than 16 bits (unrelated float scales) require that `Quant`, and then
  approximate `s_k / s_y` with the requantisation precision.
* **Concat** on the channel axis becomes a `concat`.  The output keeps one
  scale per channel.  A following `linear` folds per-channel input scales that
  are small multiples of a common step into its weight columns.

### Threshold activations

For outputs with few bits, a `linear` stage can replace bias + ReLU + `Quant`
by `2^B − 1` sorted integer thresholds per channel on the raw sum (FINN's
`MultiThreshold`): `y = BASE[j] + #{k : acc >= T[j][k]}`.

* The quantiser is monotone in the sum, so the thresholds are computed exactly
  with rational arithmetic, for every rounding mode.  The result is exact for
  non-dyadic scales and folded BatchNorm, where the multiplier form is only
  approximate.
* Thresholds that every reachable sum passes are folded into `BASE`.
* The comparisons form a thermometer code, counted by binary search
  (`log2` multiplexer levels).
* `thresholds="auto"` uses them when the multiplier form is inexact and the
  output has at most 4 bits.

## 4. Branches and joins

The importer visits the ONNX graph in topological order, and the IR is a
topologically ordered graph whose last node is the output.  A chain of nodes
fused into one stage stops at a tensor read by several nodes.  The top level
broadcasts such a stream through `<net>_fork`:

* the beat is offered to every reader;
* each reader that takes it is marked done until all have;
* `out_valid` never depends on `out_ready`.

A join (`add`, `concat`) takes one beat from every input on the same clock:
input `k` is ready when the stage advances and all other inputs are valid.  All
valid signals come from registers, so no combinational path crosses branches.

### Branch FIFOs and deadlock

A branch whose stages need many input beats before producing an output (line
buffers) holds the others back.  Once the short branch is full, the broadcast
stalls, and the long branch never gets its beats.  Every join input therefore
has a `fifo` (`digitalify/ir/dag.py`).

For every stream, `N(j)` is the last network-input beat that output beat `j`
depends on.  It is composed from each stage's own dependency:

* `swg`: the window's last pixel;
* `pad`: the last real pixel before the position;
* `crop`: the pixel it passes;
* `global_pool`, `flatten`: the whole tensor;
* `upsample`: the input pixel of the block; `unflatten`: the vector;
* every other stage: the same beat.

With `T_k(j) = N_k(j) + A_k / cpb`, where `A_k` is the latency of branch `k`
in clocks and `cpb` the clocks per input beat, the FIFO of input `k` holds at
most

    depth_k = max_j #{i : T_k(i) < max_m T_m(j)} − j

beats, counted over successive inferences.  With `A = 0` this is the smallest
depth that cannot deadlock, the FIFO's `lag`.

A branch also lags behind by the time its folded stages take, not only by
their latency: in a U-Net the skip connection waits for a whole descent
through folded convolutions and an upsampling.  `schedule` follows every
stage beat by beat (a linear stage starts a beat once its input is there and
the previous beat is done; every FIFO deep enough) and counts the beats each
join FIFO holds.  The planner suggests the larger of the two counts plus 2.

### Smoothing FIFOs

A sliding window emits nothing on the padding border, on the first `KH-1` rows
and on the rows a stride skips, then a burst of windows.  A folded `linear`
behind it would idle in the gaps.  So each `linear` on an image has a `fifo` in
front of it.  Its depth is found by following the chain beat by beat:

* the dense stream of the chain (the padded image, or the input of a crop)
  advances one beat per clock;
* real beats wait for the producer: its 2-beat skid buffer, the network
  input it needs, and its peak rate.  A linear producer runs at its own
  service time; any other stage (a join, a pool) no faster than the slowest
  linear stage it waits for, since a stall it passes back cannot be made up
  by a stage with no slack; the network input comes one beat per clock;
* the depth is the smallest that keeps the planned clocks per inference;
  the planner suggests it plus 2.

### Border FIFOs

While a `pad` emits a run of border beats, the chain takes nothing from its
producer, which stalls once its skid buffer is full.  When the producer is
itself the bottleneck, the clocks it loses are never made up: a causal conv
of dilation 8 emits 16 border beats at the start of every sequence and, behind
a producer folded to the same rate, ran 3 % slower than planned.  Every `pad`
therefore has a `fifo` in front of it that lets the producer keep going; the
windows that wait meanwhile go to the smoothing FIFO.  The same beat-by-beat
model sizes it (the producer then holds 2 + depth beats ahead of the chain):
first the smallest border depth that keeps the period with an unlimited
smoothing FIFO, then the smallest smoothing depth with that border FIFO.

An `upsample` emits the replayed rows of a block without taking input, so it
has a border FIFO too, sized from the same schedule.

Fully parallel stages get depth 0, and a FIFO of depth 0 is removed from the
design.

### Checking the depths: a model of the handshakes

Each model above looks at one join or one window chain.  Their couplings can
still stall a stage with no slack: a broadcast waits for its slowest reader,
so a full skip FIFO stops the stage that also feeds the long branch, and an
upsampling held up by a folded stage after it holds up the stage before it.
`digitalify/ir/flowsim.py` replays the control of the generated VHDL clock by
clock: the counters and pipeline registers of every core, the skid buffers,
the broadcasts, joins and FIFOs, the input offered one beat per clock.  It
reproduces the clocks per inference of GHDL without backpressure on the whole
benchmark, in a fraction of a second per network.  The planner runs it on
every plan: while the network is slower than its slowest stage, the FIFOs
that were full, and the absent ones whose producer was held up, get deeper;
then each goes back to its first depth if the network keeps its rate without
the extra words.  If no depth helps, the plan gets a note with the simulated
rate.

### FIFO hardware

The FIFO is a memory with a registered read.  It goes to block RAM when it is
deeper than 64 words and holds at least 9216 bits, otherwise to LUTRAM.  The
generated VHDL forces the choice with `ram_style`.

## 5. Folding

`linear` takes two parallelism parameters:

* `PE`: output neurons computed in parallel (divides `out_features`);
* `SIMD`: inputs multiplied in parallel per neuron (divides `in_features`).

`PE = out`, `SIMD = in` is the fully parallel unit: one multiplier per weight,
weights as constants, one beat per clock.  Otherwise the unit is folded:

* It needs `PE·SIMD` multipliers and takes `NF·SF` clocks per beat, where
  `NF = out/PE` and `SF = in/SIMD`.
* The input vector is latched and rotated by `SIMD` elements per clock.  The
  next beat is latched while the last work item of the current one issues, so
  there is no bubble between beats.
* The weights live in a ROM indexed by the fold counters, one word of
  `PE·SIMD` weights per work item.  It is a constant array in LUTs, or, with
  the `memory` knob set to `bram`, an initialised array signal with
  `rom_style = "block"` that Vivado maps to block RAM.  Block RAM is read
  through two registers (the synchronous read, then the output register
  that synthesis packs into the block), while tags and the input slice
  follow in fabric registers.  With the `products` register, a fabric
  register follows the block RAM, so its slow clock-to-out does not reach
  the multipliers.
* `PE` accumulators sum over `SF` clocks.  A finalisation register then adds
  the bias, applies ReLU and requantises `PE` neurons per clock into the output
  vector.  The output beat goes out after the last neuron group.
* The datapath is a pipeline of work items (`PE` neurons × `SIMD` inputs).
  Each item carries tags through the registers: valid, first / last synapse
  fold, neuron fold.

For a convolution, one output pixel is one `linear` beat, so folding the
`linear` of a conv layer trades multipliers against frame rate in exactly the
ratio `NF·SF`.

### Pipeline registers

The `pipeline` knob places registers in both architectures:

* `products`: after the products, and in folded units also after the
  weight-ROM word;
* `tree` / `tree:K`: inside the adder tree, every level or every K levels;
* `acc`: after the last tree level and the bias;
* `mult` / `mult:K`: after the requantisation product (K registers) or the
  threshold comparisons;
* `round`: after the rounding decision;
* `pool`: halfway through the `pool` tree, when the tree has 2 or more levels.

Details of the datapath:

* **Rounding.**  `clip(floor + inc)` is decided from the floor alone:
  `floor >= CLIP_MAX` gives `CLIP_MAX`, `floor < CLIP_MIN` gives `CLIP_MIN`,
  otherwise `floor + inc` fits the output.  The first clock registers the low
  `Y_W` bits of the floor, the round-up bit and two saturation flags.  The
  second is a `Y_W`-bit increment and a multiplexer.
* **No wide comparison.**  The discarded bits `r` are compared with
  `half = 2^(SHIFT-1)` through the guard bit `p(SHIFT-1)` and the OR of the
  sticky bits below it:
  * `r > half` is guard and sticky;
  * `r = half` is guard and not sticky;
  * `r /= 0` is guard or sticky.

  The saturation flags compare the floor on its `FL_W = P_W - min(SHIFT)`
  significant bits.
* **Wide products.**  A product that does not fit one DSP multiplier becomes a
  cascade of DSP blocks.  The `mult:K` registers after it let synthesis fill
  each block's internal registers.  `pipeline=True` uses K = 3 for these
  products.
* **Pool tree.**  `pool` reduces each channel's window with a balanced max /
  sum tree of `ceil(log2 K)` levels.  Sums wrap at the tree width.

## 6. Plans and estimates

`digitalify.plan` (`digitalify/planner.py`) turns an objective into per-stage
knobs:

* `linear`: `fold`, `pipeline`, `thresholds`, `memory`;
* `pool`: `pipeline`;
* `fifo`: `depth`.

The steady-state cost of a stage is `max(in beats, out beats)` clocks per
tensor, times `NF·SF` for a folded `linear`.  The slowest stage sets the frame
rate.

* **Throughput target.**  The target gives a budget of `f_clk / fps` clocks,
  and each `linear` takes the smallest `PE·SIMD` (then the smallest `PE`) that
  fits it.  When a stage that cannot fold (`pad`, a fixed knob) exceeds the
  budget, the budget becomes that stage's cost, so the others do not spend
  multipliers on throughput the network cannot reach.
* **Resource budget.**  A share of the device, or counts per resource.  The
  planner binary-searches the clocks-per-inference budget, over the values the
  folds can reach, for the fastest plan whose estimated resources fit.  Without
  `fps` the budget is the whole device.  With `fps` and a budget, the target is
  lowered when it does not fit.
* **FIFOs.**  FIFO depths are re-derived for every candidate plan, since they
  depend on the folds.
* **Weight memory.**  Folded stages start with LUT ROMs; the ROMs that save
  the most LUTs per block-RAM tile move to block RAM while that lowers the
  larger of the LUT and BRAM shares of the budget, or while the LUTs do not
  fit.  A ROM that saves fewer than 64 LUTs per tile stays in LUTs.

Latency is the longest path through the graph, in clocks without stalls.  The
device profile (`digitalify/device.py`) supplies the DSP multiplier width (for
`mult:K`), the nominal clock and the resources of the part.

A plan is a plain JSON or YAML file.  The generator validates it against the
network (stage names, types, divisibility) and recomputes the estimates, so a
hand-edited plan is safe to build.

### Resource model

`digitalify/cost.py` estimates LUT, FF, DSP and BRAM per stage from structural
quantities:

* **Constant products** (fully parallel `linear`): shift-add terms (canonical
  signed digits of each weight) times the adder width.  With a signed input
  the adders are sign-extended over the whole sum width.  After a ReLU the
  input is unsigned and the adders are about half as wide.
* **Folded `linear`**: the active multiplier lanes and their weight-ROM bits
  (in LUTs) or block-RAM tiles.  Synthesis removes a lane whose weights are
  all zero, which matters for depthwise layers lowered as dense matrices.
* **Registered bits**: the bits of every pipeline and skid register.
* **Line buffers and window registers.**
* **Joins**: adder and requantisation widths of `add`.
* **FIFOs**: LUTRAM (`width · 2/3 · ceil(depth / 32)` LUTs) and control logic.

LUTs and FFs are linear in these quantities, with non-negative coefficients
fitted on Vivado's per-stage utilisation (`report_utilization
-hierarchical`).  DSPs and block RAMs follow mapping rules:

* A variable product goes to DSP blocks when the product of the operand widths
  exceeds 64.  Blocks are counted from the unsigned port widths (24 × 17 on
  DSP48E1).  Constant products never use DSPs.
* A line buffer of at least 640 bits goes to block RAM.  Of the `EH - 1`
  buffers (`KH - 1` without dilation), only the one read into the window
  register does; the others are LUTRAM.
* A weight ROM in LUTs stays in LUTs.  A weight ROM in block RAM stores only
  its distinct varying bit columns (constant columns become logic, identical
  ones are shared), and its depth is not split: it takes the cheapest RAMB18
  or RAMB36 shape that holds it whole.
* FIFOs follow the rule in section 4.

`digitalify/calibration.py` synthesises the benchmark networks under several
plans and saves the plans with the per-stage utilisation
(`benchmarks/calibration/`), so the features can be changed and refitted
without Vivado.  The fitted model of each device family is
`digitalify/cost_models/<family>.json`.  Its error is measured by leaving each
network out of the fit in turn.  Families without their own calibration use the
7-series model.

## 7. Verification

* **Reference model** (`digitalify.testing.reference`): one function per stage
  on `(n, H, W, C)` integer tensors.  It is the specification of the hardware.
* **`verify`**: converts stream-order integers to NCHW, runs QONNX and maps the
  outputs back.  Steps that are only approximate in integers (non-dyadic scales
  without thresholds, average divisors) can differ by one LSB at rounding ties.
  `verify` reports these as approximate.
* **`simulate`**: a self-checking streaming testbench in GHDL.
  * It sends all beats of `n` test tensors back to back.  With
    `backpressure=True` (the default) it drives `in_valid` and `out_ready` from
    pseudo-random patterns.
  * It compares every output beat in order and counts a test tensor as passed
    when all of its beats match.
  * It checks the protocol: `out_valid` and `out_data` must stay stable while
    `out_ready = '0'`.
  * It fails on a timeout if beats are missing.
  * It reports cycle counts (first output, total), so throughput and latency
    are measured as well as estimated.

## 8. Code layout

```
digitalify/
├── ir/                       IntType, IRNode, IRGraph; dag.py: beat dependencies, FIFO depths;
│                             flowsim.py: clock-by-clock model of the handshakes
├── frontend/qonnx_importer   lowering of the ONNX patterns above; attention.py: the attention rewrite
├── fixedpoint.py             fixed-point softmax and layer norm (the stages' specification)
├── operators/
│   ├── base.py               ports, core / skid wrapping, fork, pipeline option
│   ├── linear.py             fully parallel and folded matrix-vector unit
│   ├── window.py             pad, crop, swg, pool, global_pool, flatten, unflatten, upsample
│   ├── recurrent.py          lstm (gate unit: a linear sub-entity)
│   ├── transformer.py        attention, layernorm (fixed schedules)
│   ├── merge.py              add, concat, fifo
│   ├── activations.py        relu, lut, requant
│   └── registry.py           op type → operator class
├── backend/vhdl/generator    top level: stages, forks, valid / ready / data wiring
├── planner.py, device.py     per-stage knobs from an objective; device profiles
├── cost.py, cost_models/     resource model and its coefficients
├── calibration.py            syntheses that calibrate the resource model
└── testing/                  reference model, streaming testbench, QONNX builders
```

## 9. Limitations

* `Mul` of two tensors (squeeze-and-excitation, gating) is not supported:
  it needs a whole tensor buffered in one branch.  Attention is supported as
  a pattern (above), not through a generic product of two tensors.
* No AXI4-Stream / Avalon-ST top-level wrappers; the ports follow the same
  rules, so a wrapper only renames them.
* Pipeline registers are chosen per stage type, not from timing.
* The resource model is calibrated for 7-series only.
* UltraRAM is not used.  On UltraScale+ it cannot be initialised by the
  bitstream, so weights in UltraRAM would need a loading interface.
* In a fully parallel stage whose requantisation product follows the `acc`
  register directly (no ReLU), synthesis absorbs that register into the DSP.
  The last tree level plus the bias then becomes the critical path.
* A folded grouped or depthwise convolution stores the zeros of its
  block-diagonal weight matrix in the ROM and spends multiplier slots on them,
  so it needs `groups` times more clocks or multipliers than necessary.
* Padding is a separate stage that emits `Hp·Wp` beats per `H·W` input pixels,
  so a padded convolution on a small image runs at `H·W / (Hp·Wp)` of the input
  rate.
* A TCN processes the whole sequence of the model's input at every inference:
  there is no incremental mode that reuses the previous time steps when the
  sequence slides by one.  A classifier that reads only the last time step
  still computes every step of the layers before it.
* A transposed convolution whose kernel differs from its stride multiplies the
  zeros it inserts: `(S_H·S_W)` times more products than needed.  The
  kernel = stride case (the usual U-Net up-convolution) has no such waste.
* `Resize` only by nearest neighbour and integer factors (no bilinear).
* LSTMs run forward only and batch first; bidirectional layers would need the
  whole sequence before the first step.  The last cell state cannot be an
  output.  Brevitas' `QuantRNN` has no QONNX export, and Brevitas has no GRU.
* An LSTM computes one step at a time: the gate unit waits for the previous
  hidden state, so a fully parallel gate unit still spends 7 or more clocks
  per step.  Several independent sequences interleaved in the loop would use
  it fully; not done.
* Attention is self-attention without masks (no causal or padding mask, no
  cross-attention, no `need_weights` output); a `LayerNormalization` needs a
  `Quant` after it and normalises the last axis only.
* The `attention` and `layernorm` stages are sequential (one score, one
  exponential or one element per clock) and have no knob: their schedule
  bounds the throughput (about 15,000 inferences/s at 200 MHz for `tf_har`).
  Parallel heads or rows, a pipelined exponential and a square root computed
  two bits per clock are the obvious ways to go faster; not done.  Their wide
  fixed-point products (up to about 90 bits) are not pipelined either.
