# Digitalify

Digitalify turns a quantised neural network in **QONNX** format into synthesisable, **bit-exact**, streaming VHDL-2008.

The model can come from Brevitas (`export_qonnx`), from QKeras (through `qonnx.converters`) or be built by hand. The output is plain VHDL with no vendor primitives, ready for Vivado, Quartus or any other synthesis flow. Digitalify supports MLPs, 1-D and 2-D convolutional networks, residual and inception-like networks, temporal convolutional networks (TCN), convolutional autoencoders and U-Nets, LSTMs, transformer encoders, and does not depend on any training framework.

You give it a model, a device and an objective: a throughput, a resource budget, or both. Digitalify proposes the parallelism of every layer, estimates throughput, latency and resources, and lets you change any choice before generating the hardware. It is meant to be used from a Jupyter notebook.

```
QONNX model ──► from_qonnx ──► IRGraph (integer stages) ──► plan ──► VHDLGenerator ──► VHDL
                                     │                                                    │
                                     └─ verify: integer model ≡ QONNX     simulate: VHDL ≡ integer model (GHDL)
```

`verify` and `simulate` together show that the hardware computes exactly what the QONNX model computes.

## Installation

```bash
pip install -e .                 # numpy, onnx, qonnx, pyyaml
pip install -e ".[notebook]"     # + jupyter, ipywidgets (the plan editor)
pip install -e ".[dev]"          # + pytest
```

Python ≥ 3.10. Simulation needs [GHDL](https://github.com/ghdl/ghdl/releases) ≥ 3.0, on `PATH` or pointed to by the `DIGITALIFY_GHDL` environment variable. Synthesis from the notebook needs Vivado (see [Benchmark](#benchmark)).

## Quick start

In a notebook:

```python
import digitalify

model = "model.onnx"        # e.g. brevitas.export.export_qonnx(net, torch.randn(1, 3, 32, 32), "model.onnx")

ui = digitalify.interface(model, device="kv260", fps=20_000)
ui                          # plan editor: knobs per stage, estimates, Build / Simulate / Save
```

The editor shows one row per stage with its knobs and estimates. These update at every change. Buttons re-plan for another device or objective (your edits are kept), build the VHDL, simulate it in GHDL and save the plan. The same steps from code:

```python
p = digitalify.plan(model, device="kv260", fps=20_000)       # or budget=0.5, or both
p.save("plan.json")                                           # JSON or YAML, editable by hand

files = digitalify.convert(model, plan=p, output_dir="vhdl_out/")
print(digitalify.verify(model).summary())                     # integer model vs QONNX
# [PASSED]  64/64 vectors match QONNX, max error 0 LSB
print(digitalify.simulate(model, plan=p).summary())           # VHDL vs integer model, GHDL
# [PASSED]  16 passed, 0 failed, 1752 cycles (first output after 368)
```

`digitalify.from_qonnx(model).summary()` lists the stages that will be built.

No model at hand? `digitalify.testing` builds QONNX models with plain `onnx.helper`:

```python
from digitalify.testing import make_cnn, make_mlp

mlp = make_mlp([16, 8, 4], weight_bits=4, act_bits=6, output_bits=8)
cnn = make_cnn((3, 32, 32), [
    dict(type="conv", out=8, kernel=3, pad=1),          # + ReLU + 6-bit Quant
    dict(type="maxpool"),
    dict(type="block", body=[dict(type="conv", out=8, kernel=3, pad=1),     # residual block
                             dict(type="conv", out=8, kernel=3, pad=1, relu=False, bits=5)]),
    dict(type="gap"),
    dict(type="flatten"),
    dict(type="linear", out=10, relu=False, bits=8),
])
```

[examples/simple_network.ipynb](examples/simple_network.ipynb) walks through the whole flow. [examples/benchmark.ipynb](examples/benchmark.ipynb) runs the benchmark. [examples/mnist](examples/mnist) trains a small Brevitas CNN on MNIST and runs it end to end: the integer model reaches the same 98.4 % accuracy as Brevitas.

## Plans

A plan holds the knobs of every stage:

| Stage | Knob | Meaning |
|---|---|---|
| `linear` | `fold: [PE, SIMD]` | `PE` outputs × `SIMD` inputs per clock; `[out, in]` is fully parallel |
| `linear` | `memory` | where a folded stage keeps its weights: `lut` (distributed ROM) or `bram` (block RAM) |
| `linear` | `pipeline` | registers inside the stage (see [Pipelining](#pipelining)) |
| `linear` | `thresholds` | requantise with threshold comparisons (`true`) or a multiplier (`false`) |
| `pool` | `pipeline` | `["pool"]`: a register halfway through the window tree |
| `fifo` | `depth` | words of the FIFO; 0 removes it |

The planner chooses them as follows:

* **Folding.** Each `linear` stage gets the fewest multipliers that keep up with `fps` at the clock, and ties go to fewer PEs. The default clock is the device's nominal one: 200 MHz on 7-series, 300 MHz on UltraScale(+), 350 MHz on Versal. If a stage cannot keep up (a padding stage, or a knob you fixed), the plan says so, and the other stages are balanced to that bottleneck.
* **Budget.** `budget` is a share of every resource (`0.5`) or counts and shares per resource (`{"luts": 20000, "dsps": 0.1}`). Without `fps` the planner finds the fastest plan that fits the budget, or the whole device. With both, the target is lowered when it does not fit, and a note says so.
* **Pipelining.** Every register the stage can use. Wide requantisation products also get as many registers as the device's DSP multiplier needs (25 × 18 on 7-series, 27 × 18 on UltraScale(+), 27 × 24 on Versal).
* **Weight memory.** Fully parallel stages have their weights in the logic. Folded stages start with LUT ROMs. The ROMs that save the most LUTs per block-RAM tile then move to block RAM, as long as that lowers the larger of the LUT and BRAM shares of the budget (or the device), or the LUTs do not fit. A ROM that saves fewer than 64 LUTs per tile stays in LUTs.
* **Thresholds.** The `"auto"` rule of `from_qonnx` (see [Threshold activations](#threshold-activations)).
* **FIFO depths.** These are the depths that keep the planned rate without deadlock (see [Branches and FIFOs](#branches-and-fifos)).
* **Your edits.** `keep=` takes an edited plan. Every knob that differs from what the planner suggests for that plan's own device and objective stays fixed, and the rest are re-planned. The editor's **Re-plan** works this way. `fixed={"linear_1": {"fold": (2, 40)}}` fixes knobs from code.

The estimates are:

* **Throughput.** Clocks per inference in steady state, set by the slowest stage. GHDL simulations of the benchmark CNNs, the autoencoder, the U-Net and the LSTM, at two or three throughputs each, reach it exactly in steady state; the TCN within 1 %. The planner checks every plan with a clock-by-clock model of the handshakes, which reproduces GHDL, and deepens the FIFOs that would hold the network back.
* **Latency.** Clocks without stalls along the slowest path.
* **Resources.** LUT, FF, DSP and BRAM from the [resource model](#resource-model).

A plan is checked against the network before it is built: stage names and types, and folds that divide their layer. A plan built for another network is rejected with a message.

```python
p = digitalify.plan(cifar, device="xc7a35t", budget={"luts": 0.5})
print(p.summary())
# stage     fold (PE, SIMD)  mults  clocks/inf  latency  LUT    FF     DSP  BRAM  pipeline
# linear_0  2 x 9            18     24,576      35       1,130  1,198  0    0     products, tree, acc, mult, round
# pool_0    -                -      256         3        92     317    0    0     pool
# ...
# Estimate: 24,576 clocks per inference (bottleneck linear_0) -> 8,138 inferences/s at 200 MHz; ...
# Resources (estimated, whole network): 9,157 LUT (44%), 17,093 FF (41.1%), 0 DSP (0%), 6.5 BRAM (13%)
```

Without a plan, `convert` and `simulate` take the knobs directly: `folding={"linear_0": (2, 3)}`, `memory={"linear_0": "bram"}`, `pipeline=True` (or a list of registers) and `device=`. Stages without a knob are fully parallel with one register.

## Supported QONNX patterns

| QONNX pattern | Hardware stages |
|---|---|
| `Quant` on the graph input (or an input with an integer QONNX DataType) | input stream type and scale |
| `MatMul` / `Gemm` with `Quant(W)` weights | `linear` |
| `Conv` 1-D / 2-D: any kernel, stride, dilation, zero padding (asymmetric too, as in causal convolutions), groups (depthwise) | `[pad] → swg → linear` |
| `ConvTranspose` 1-D / 2-D, kernel = stride, no padding (the U-Net "up-conv") | `linear → upsample` (one linear stage computes the whole block of output pixels of an input pixel) |
| `ConvTranspose` with any other kernel, stride, padding or `output_padding` | `upsample` (zero insertion) `→ [pad] → swg → linear` with the flipped kernel |
| `Resize` / `Upsample`, nearest neighbour by integer factors | `upsample` |
| `Slice` of the time / spatial axes with step 1 (a TCN's "chomp", the last time step) | `crop` |
| `QuantLSTMCell` (Brevitas `QuantLSTM`: one node per layer, batch first, CIFG too) | `lstm` |
| `Gather` of one time step of a sequence (e.g. the last one) | `crop` |
| `MatMul` on a sequence `(T, C)` (a linear layer applied to every time step) | `linear`, one beat per time step |
| Multi-head self-attention (Brevitas `QuantMultiheadAttention`: Q·K, `Softmax`, `Quant`, ·V around `Slice` / `Reshape` / `Transpose`) | `linear` (the QKV projection, Q, K and V quantised in it) `→ attention` |
| `LayerNormalization` over the channels, then `Quant` | `layernorm` |
| `ReduceMean` over the time axis of a sequence | `global_pool` |
| … each followed by `[Add / Sub / Mul / Div by constants, BatchNormalization]… [Relu] [Quant]` | fused into the `linear` stage |
| `MaxPool` (with padding) / `AveragePool` (no padding) | `[pad] → swg → pool` |
| `GlobalAveragePool` | `global_pool` |
| `Pad` (constant zero) | `pad` |
| `Flatten` / `Reshape` of an image into a vector | `flatten` (the next layer's weights are permuted) |
| `Reshape` of a vector into an image that image layers read (an autoencoder's decoder) | `unflatten` |
| `Relu` | `relu` |
| `[Relu] Quant` on a quantised tensor | `requant` |
| Any chain of elementwise ops ending in `Quant` (`Sigmoid`, `Tanh`, `Clip`, `LeakyRelu`, `HardSigmoid`, `Elu`, `Mul`/`Add` by constants, …) | `lut`: a table computed by running the chain with qonnx (input range ≤ 4096 values) |
| `Flatten`, `Reshape`, `Identity`, `Squeeze`, `Unsqueeze` on vectors; a `Transpose` that only moves axes of size 1 | free |
| A tensor read by several nodes (residual shortcut, inception branches) | broadcast to every branch |
| `Add` of two tensors of the same shape, `[Relu] [Quant]` after it | `add` |
| `Concat` on the channel axis | `concat` |

Weights can have any bit width and per-tensor or per-channel scales. Each activation tensor has its own width and signedness, e.g. INT8 input → UINT4 hidden → INT8 output. If no `Quant` follows a layer, its accumulator is the output.

Anything else is rejected at import time, before any VHDL is written:

* `UnsupportedOperatorError`: unknown op, `Add` with broadcasting, `Concat` off the channel axis, a branch that does not reach the output, `Slice` of the channel axis or with a step, `Resize` other than nearest neighbour by integer factors, grouped or dilated `ConvTranspose`, bidirectional LSTMs or a used last cell state, attention masks, cross-attention, an unquantised softmax or layer norm, bipolar 1-bit quantisation, ...
* `QONNXImportError`: unquantised input or weights, non-zero zero-point, an `Add` of tensors with unrelated scales and no `Quant` after it.

### LSTMs

Brevitas exports a `QuantLSTM` layer as a `QuantLSTMCell` node, which qonnx cannot run by itself. Digitalify registers an implementation of it (`digitalify/frontend/lstm_cell.py`) that reproduces Brevitas exactly, so `verify` works as for any other model. In hardware, an `lstm` stage takes one time step per input beat and keeps the hidden and cell states:

* **Gates.** Every gate is a monotone function of an integer sum over `[x, h]`. A `linear` unit computes the sums, folded by the plan's `fold` knob like any linear stage. It requantises them to the accumulator's code, and a table gives the sigmoid or tanh. The importer uses that form only where it is exact on every reachable sum; otherwise the gates are thresholds on the sum, also exact, but larger.
* **Cell update.** `c = clip(rq(f·c) + rq(i·g))`, `h = rq(o·tanh(c))`, with `tanh(c)` from a table. Every requantisation factor is checked exhaustively over the reachable products.
* **Rate.** A step is a loop through the gate unit, so the stage takes one time step every few clocks (7 for `lstm_har` fully parallel), more when the gate unit is folded (72 with 2 × 38 multipliers). The plan's estimate counts them exactly.

QONNX computes the LSTM in float32. Where float32 cannot hold a value exactly, it rounds by its own arithmetic, and the recurrence carries any difference from the exact hardware on. With Brevitas' defaults that never happens. It can happen when the cell state and the tanh outputs have different scales (a product lands within float32 rounding of half an LSB), or when the input and the hidden state have very different scales (the gate sums exceed 24 bits). The importer warns in both cases.

### Transformers

Brevitas exports `QuantMultiheadAttention` as plain ONNX: one projection to Q, K and V, then `Slice`, `Reshape`, `Transpose` into heads, Q divided by the square root of the head width, a `Quant` on Q, K and V, `Softmax` of Q·K, a `Quant` on the probabilities, the product with V and the heads merged back. The importer finds the subgraph around every `Softmax`. It runs the layout ops on a tensor of indices, which tells it which token and which feature every element of every head comes from, so it accepts any arrangement that is a per-token multi-head self-attention. The projection becomes a `linear` stage on every time step, with the division and the Q, K, V quantisers fused into its requantisation. The rest becomes one `attention` stage:

* it stores the quantised Q, K, V of the T time steps of an inference in one of two banks, while the next inference loads into the other;
* per query and per head, it computes the scores Q·K, the exponentials, their sum, a reciprocal, the quantised probabilities and their weighted sum of V;
* it emits one beat per time step, the heads side by side. The `Quant` before the output projection follows as a `requant` stage.

`LayerNormalization` followed by a `Quant` becomes a `layernorm` stage, per time step: sums, an integer square root and a division, one bit per clock, then the normalised values requantised one per clock.

**Exactness.** Softmax and layer normalisation have no exact integer form, since exp and sqrt are irrational. Both stages compute the real-valued result in fixed point with guard bits. The importer sizes the guard bits so that the error stays below 2^-30 output LSB (`digitalify/fixedpoint.py` derives the bounds). The output code is then the correctly rounded one unless the real value lies within 2^-30 LSB of a rounding boundary: about two values in a billion. float32 is far coarser. Its softmax is uncertain by about 1e-5 LSB, and for a sequence of two equal scores it rounds 127.4999992 to 127.5 and then to 128. So `verify` checks models with `Softmax` or `LayerNormalization` against QONNX executed in float64 (`precision="auto"`). The tests compare both stages with 60-digit decimal arithmetic.

**Rate.** Both stages run a fixed schedule, which the plan counts exactly:

* attention: `T · (H · (3·T + K·T + Q + 1) + 1) + 1` clocks per inference, with `K` exp tables (2 or 3) and `Q` ≈ 40 quotient bits;
* layer norm: `3·n + R + Q + 2` clocks per time step, with `R` and `Q` the bits of the square root and of the reciprocal.

They have no knobs yet, so they set a ceiling on throughput: about 15,000 inferences/s at 200 MHz for `tf_har` (32 steps, 2 heads of 8).

Brevitas leaves the output of `QuantMultiheadAttention` and of a `QuantLinear` unquantised, with scales unrelated to the input's. A residual sum then needs a `QuantIdentity` after the `Add`, as in a ResNet. `LayerNorm` needs a `QuantIdentity` after it too.

## Integer arithmetic

For a layer with input scale `s_x`, per-output-channel weight scale `s_w[j]` and output `Quant` scale `s_y[j]`:

```
acc[j] = Σ_i q_w[j,i] · q_x[i] · 2^F  +  bias[j]              (bias in units of s_x·s_w/2^F)
q_y[j] = clip( round( acc[j] · MULT[j] / 2^SHIFT[j] ) )        MULT/2^SHIFT = s_x·s_w[j]/s_y[j]
```

* With power-of-two scales (the usual choice in Brevitas, QKeras and hls4ml) `MULT / 2^SHIFT` is exact. Other scales use a 32-bit fixed-point multiplier (`max_mult_bits`).
* Float biases and folded BatchNorm offsets get `F` fractional accumulator bits (`max_bias_frac_bits`, default 16).
* All seven QONNX rounding modes are implemented: `ROUND` (half-even), `HALF_UP`, `HALF_DOWN`, `FLOOR`, `CEIL`, `UP`, `DOWN`.
* Accumulator widths come from interval analysis of the actual weights and input range: they never overflow and are no wider than needed.

The `add` stage first multiplies each input by a small integer so that all inputs count the same step. For example, scales `0.25` and `0.125` give factors ×1 and ×2. It then requantises the sum like a `linear` stage. Unrelated float scales have no small common step. Those need a `Quant` after the `Add`, and the factors then approximate the scale ratios. After a `concat`, channels can have different scales; the next `linear` folds them into its weight columns.

### Threshold activations

The output quantiser is monotone in `acc`. So for a `B`-bit output, bias + [ReLU] + `Quant` can be replaced by `2^B − 1` integer thresholds per channel:

```
q_y[j] = BASE[j] + #{k : Σ_i q_w[j,i]·q_x[i]  ≥  T[j][k]}
```

The thresholds are computed with exact rational arithmetic, so the result is exact for any scale, bias and rounding mode, including folded BatchNorm. The hardware has no multiplier: one comparator per threshold and a binary search over the resulting thermometer code. `from_qonnx(model, thresholds=...)` controls their use:

* `"auto"` (the default) uses them when the multiplier form would be approximate and the output has at most 4 bits;
* `True` uses them for outputs of up to 8 bits;
* `False` never uses them.

## Generated hardware

### Streams and handshake

A tensor of shape `(C, H, W)` travels as `H·W` beats in raster order, one pixel (all `C` channels) per beat; a vector is a single beat. Inside a beat, element `i` with `B` bits is `data((i+1)*B-1 downto i*B)`. `ir.onnx_to_stream` and `ir.stream_to_onnx` convert from and to ONNX's NCHW layout, and `ir.quantize_input(x)` applies the input `Quant` to real-valued data.

Every stage and the top level have the same ports:

```
clk, rst
in_valid,  in_ready,  in_data       -- a beat moves when valid and ready are both '1'
out_valid, out_ready, out_data      -- (AXI4-Stream rules)
```

Each stage is a core that advances on a clock enable, followed by a two-register skid buffer whose registered `in_ready` is that enable. `out_ready` never reaches `in_ready` combinationally, so back-pressure costs no timing however deep the network.

```
vhdl_out/
├── cnn_skid.vhd       # shared skid buffer
├── cnn_fork.vhd       # broadcast to several branches (branching networks)
├── cnn_pad_0.vhd      # zero border
├── cnn_swg_0.vhd      # sliding window generator (line buffers)
├── cnn_linear_0.vhd   # matrix-vector unit
├── ...
└── cnn_top.vhd        # stages wired with valid / ready / data
```

### Stages

| Stage | Function | Rate |
|---|---|---|
| `linear` | `requant(relu(W·x + b))` on every beat | 1 beat/clock; folded: 1 beat per `(out/PE)·(in/SIMD)` clocks |
| `pad` | border pixels of a constant value | emits `Hp·Wp` beats per `H·W` |
| `swg` | `KH-1` line buffers + window registers → one `KH·KW·C` window per output position | 1 pixel/clock |
| `pool` | per-channel max / sum over a window (balanced tree) | 1/clock |
| `global_pool` | per-channel sum over all pixels | 1 pixel/clock |
| `flatten` | collects all pixels into one beat | 1 pixel/clock |
| `relu`, `requant`, `lut` | elementwise | 1/clock |
| `add` | elementwise sum of branches, `[ReLU]`, requantisation | 1 beat/clock from every input |
| `concat` | the branches' beats side by side | 1 beat/clock from every input |
| `fifo` | first-in first-out buffer in LUTRAM or block RAM | 1/clock |

A convolution is `[pad] → swg → linear`: the window beat feeds the same matrix-vector unit as a dense layer, with the weights reshaped to `(C_out, KH·KW·C_in)`. Grouped and depthwise convolutions use a block-sparse weight matrix, whose zeros synthesis removes in fully parallel stages.

### Folding

A fully parallel `linear` stage has one multiplier per weight, with the weights as constants, and takes one beat per clock. Folded with `(PE, SIMD)`, it computes `PE` outputs × `SIMD` inputs per clock with the weights in a ROM, and takes `(out/PE)·(in/SIMD)` clocks per beat. `PE` must divide the outputs and `SIMD` the inputs. The next beat is accepted while the last work item of the current one is issued, so there is no bubble between beats.

The weight ROM holds one word of `PE·SIMD` weights per clock of the fold. With `memory="lut"` it is a constant array that synthesis builds from LUTs. With `memory="bram"` it is an initialised array signal with `rom_style = "block"`, which Vivado maps to block RAM. It is read through the synchronous read and the block RAM's output register, and, with the `"products"` register, a register in the fabric, so the stage keeps its clock rate and gets two clocks more latency than with a LUT ROM.

### Pipelining

The `pipeline` knob places registers inside a `linear` stage:

```
products -[products]- tree level 1 -[tree]- level 2 -[tree]- ... last level
    -> +bias -[acc]- ReLU -> x MULT -[mult]- floor/round-up/saturate -[round]- +1/clip -[out]-
```

| Register | Where | Extra latency |
|---|---|---|
| `"products"` | after the products x·w (folded: also after the weight-ROM word) | 1 (folded: 2) |
| `"tree"` / `"tree:K"` | inside the adder tree, every level / every K levels | ⌈depth / K⌉ − 1, depth = ⌈log2(inputs)⌉ |
| `"acc"` | after the last tree level + bias | 1 |
| `"mult"` / `"mult:K"` | after the requantisation product (K registers), or after the threshold comparisons | K (thresholds: 1) |
| `"round"` | after the floor, round-up bit and saturation flags (multiplier requantisation) | 1 |
| `"pool"` | in `pool` stages, halfway through the window tree (windows of 3 or more pixels) | 1 |

`pipeline=True` enables all of them, with the tree registered at every level. Each register adds one clock of latency and leaves throughput unchanged. A requantisation product wider than one DSP multiplier becomes a cascade of DSP blocks; synthesis moves the `"mult:K"` registers into the cascade. In folded stages the tree is the `SIMD`-input tree, and the accumulator sits between the tree and `"acc"`.

### Branches and FIFOs

In residual blocks, inception-like modules and residual MLPs, a stream is broadcast to several branches that meet again at an `add` or a `concat`. A join takes one beat from every branch at a time.

* **Broadcast.** The top level drives every reader of a stream through a shared entity (`<name>_fork.vhd`). Each beat is offered to all branches, which may take it on different clocks.
* **Branch FIFOs.** Every input of a join goes through a `fifo` stage. A branch with a 3×3 convolution needs two rows of input before its first output. Meanwhile the shortcut must hold what it has received, otherwise the broadcast stalls and the network deadlocks. From the data dependencies of every stage, the planner computes the smallest depth that cannot deadlock (the FIFO's `lag`). It suggests that depth plus the latency difference of the branches, so the join does not slow the network down. A depth below the `lag` gets a note.
* **Smoothing FIFOs.** A sliding window emits nothing on the padding border, on the first `KH-1` rows and on the rows a stride skips, then a burst of windows. Every `linear` stage on an image has a `fifo` in front of it that absorbs these bursts, so a folded convolution keeps its planned rate. The planner sizes it by following the window chain beat by beat. A fully parallel stage gets depth 0, which removes the FIFO.
* **Border FIFOs.** While a `pad` emits its border (16 beats at the start of every sequence for a causal convolution of kernel 3 and dilation 8), it takes nothing from the stage before it, and neither does an `upsample` while it replays a row. When that stage is the bottleneck, the clocks it stalls are lost for good. A `fifo` in front of every `pad` and `upsample` lets it keep going; the planner sizes it with the same beat-by-beat model, and most get depth 0.
* **Check by a model of the handshakes.** These models each look at one join or one window chain. In a U-Net their couplings still stall stages with no slack: a skip connection waits for a whole descent through folded convolutions, and a broadcast waits for its slowest reader. The planner replays the control of the generated VHDL clock by clock (`digitalify/ir/flowsim.py`, a fraction of a second per network, the same clocks per inference as GHDL) and deepens the FIFOs that were full while the network was slower than its slowest stage; then it gives back the words that do not help.

A FIFO deeper than 64 words with at least 9216 bits goes to block RAM, smaller ones to LUTRAM; the generated VHDL sets `ram_style` accordingly.

## Resource model

`digitalify.cost` estimates LUT, FF, DSP and BRAM per stage from structural quantities: shift-add terms of the constant products, multiplier lanes and weight-ROM bits of folded stages, registered bits, line buffers and FIFO words. LUTs and FFs are linear in these quantities. The coefficients are fitted on per-stage utilisation from Vivado syntheses of the benchmark networks. DSPs and BRAMs follow the mapping rules Vivado applies:

* a variable product wider than 64 bits (width × width) uses DSP blocks; constant products do not, except a `requant` stage's factor with three or more non-zero digits on a wide input (one block per channel);
* a line buffer of at least 640 bits goes to block RAM;
* a weight ROM in block RAM stores only its distinct varying bit columns: constant columns become logic and identical columns are shared, which matters for shallow ROMs and depthwise layers. Its depth is not split: it takes the cheapest RAMB18 or RAMB36 shape that holds it whole;
* a weight ROM in LUTs stays in LUTs.

The 7-series model is fitted on 70 syntheses on an Artix-7 XC7A200T (896 stages): fully parallel and folded plans at two or three throughputs per network, plans without pipeline registers, branching networks, weight ROMs in block RAM, a TCN with dilated windows, a convolutional autoencoder and a U-Net with upsamplings, two LSTMs (one layer of 32 units, two stacked layers of 16) and two transformer encoders (2 heads over 32 steps, 4 heads over 16). Each network is predicted by a model fitted without it:

| Resource | Median error | Worst |
|---|---:|---:|
| LUT | 6 % | 43 % (fully parallel MLPs) |
| FF | 3.6 % | 82 % (an LSTM's widest gate unit; 24 % without it) |
| DSP | exact | 8 % (the transformers' wide fixed-point products) |
| BRAM | exact | exact |

UltraScale(+) and Versal use the 7-series model until they have their own calibration, and the notebook says so. The LUT estimate tends to be a few percent low, so leave some margin when a plan nearly fills a device.

To recalibrate, synthesise the calibration set and refit:

```python
from digitalify.calibration import collect
from digitalify.cost import calibrate
from digitalify.synthesis import VivadoService

with VivadoService.local(vivado_path="C:/Xilinx/2025.1/Vivado/bin/vivado.bat") as vivado:
    collect(device="xc7a200t", vivado=vivado, save_to="benchmarks/calibration/xc7a200t.json")
calibrate("benchmarks/calibration/xc7a200t.json")      # writes digitalify/cost_models/7series.json
```

## Benchmark

`digitalify.benchmark` is a fixed set of networks for judging a change on more than one model:

* `jet_mlp`: a jet-tagging MLP;
* `lowbit_mlp`: a 2-bit MLP with threshold activations;
* `anomaly_ae`: an anomaly-detection autoencoder;
* `conv_ae`: a convolutional autoencoder with a dense bottleneck and transposed convolutions;
* `mnist_cnn`: the MNIST CNN;
* `cifar_cnn`: a CIFAR-shaped CNN;
* `mobilenet_tiny`: a depthwise-separable CNN;
* `kws_1d`: a 1-D keyword-spotting CNN;
* `lut_cnn`: a CNN with lookup-table activations and BatchNorm;
* `resnet_tiny`: a small ResNet with identity and downsampling blocks;
* `res_mlp`: a residual MLP;
* `inception_tiny`: an inception-like CNN;
* `tcn_har`: a TCN for activity recognition, residual blocks of causal convolutions with dilation 1, 2, 4 and 8;
* `unet_tiny`: a two-level U-Net for segmentation, with concatenated skip connections and upsampling by a transposed convolution and by nearest resize;
* `lstm_har`: activity recognition with a quantised LSTM of 32 hidden units over 128 time steps;
* `tf_har`: activity recognition with a transformer encoder block (per-step embedding, 2-head self-attention, LayerNorm, MLP) over 32 time steps, averaged over time.

`run_benchmark` plans every case for a device and the case's throughput target. It verifies each plan against QONNX, simulates it in GHDL and, optionally, synthesises it with Vivado through [`vivado_api`](vivado_api/README.md). The report shows measured and estimated resources side by side. It can be saved as JSON in `benchmarks/results/` and compared with an earlier run.

```python
from digitalify.benchmark import run_benchmark
from digitalify.synthesis import VivadoService

report = run_benchmark(device="nexys_video")                       # plan + verify + GHDL
with VivadoService.local(vivado_path="C:/Xilinx/2025.1/Vivado/bin/vivado.bat") as vivado:
    report = run_benchmark(synthesize=True, vivado=vivado, save_to="benchmarks/results/run.json")
report                                                              # table in a notebook
```

`VivadoService(url, api_key)` uses a `vivado_api` server running elsewhere, for example one with device support that is not installed locally.

## Testing

```bash
pytest tests          # GHDL tests are skipped if GHDL is not found
```

The suite covers the rounding arithmetic, the importer's error handling, the planner, the resource model, the FIFO sizing and the model of the handshakes against GHDL. A matrix of MLPs, CNNs and branching networks runs through both `verify` (reference vs QONNX) and `simulate` (VHDL vs reference), with pipelining and folding. The MLPs vary in precision, widths, signedness, bias, scales and rounding modes. The CNNs cover padding, stride, dilation, pooling, BatchNorm, depthwise, 1-D and causal convolutions, slices, lookup-table activations, flatten, upsampling (nearest resize, transposed convolutions of every shape), a vector reshaped back into an image, image-shaped outputs, and LSTMs (one layer, stacked, CIFG, a whole sequence as output, gates by tables or by thresholds; with PyTorch and Brevitas installed, also against Brevitas itself), and transformer encoders (one to four heads, stacked blocks, a sequence as output, Brevitas' `QuantMultiheadAttention`; softmax and layer norm against 60-digit decimal arithmetic).

The generated testbench streams several test tensors back to back while throttling `in_valid` and `out_ready` pseudo-randomly. It compares every output beat in order, checks that a stalled output holds its valid and data, and fails on a timeout. It reports the cycle count (`GHDLResult.cycles`, `first_output`) and the mean interval between the first beats of successive output tensors (`GHDLResult.interval`); with `simulate(..., backpressure=False)` the interval measures full throughput, image outputs included.

## Extending the library

Adding a stage takes four steps:

1. **Frontend:** lower the QONNX pattern to `IRNode`s in `digitalify/frontend/qonnx_importer.py`.
2. **Hardware:** subclass `VHDLOperator` (`digitalify/operators/`) and implement `core(node)`. This is logic that advances when `ce = '1'` and drives `in_ready` and the output register `core_valid` / `core_data`. The base class adds the ports and the skid buffer.
3. **Register** it in `digitalify/operators/registry.py`; give it knobs in `digitalify/planner.py` and features in `digitalify/cost.py` if it has any.
4. **Reference:** add its bit-exact model to `digitalify/testing/reference.py`, then a test case under `tests/`.

## Project structure

```
digitalify/
├── __init__.py               # convert(), simulate(), verify(), plan(), interface(), __version__
├── notebook.py               # Jupyter plan editor
├── planner.py                # Plan: per-stage knobs from an objective, JSON / YAML, user edits
├── device.py                 # device profiles and boards
├── cost.py                   # resource model; cost_models/ holds the fitted coefficients
├── calibration.py            # syntheses that calibrate the resource model
├── benchmark.py              # benchmark suite, run_benchmark(), BenchmarkReport
├── synthesis.py              # VivadoService: synthesis through vivado_api
├── verify.py                 # integer model vs QONNX execution (float64 for softmax / layer norm)
├── fixedpoint.py             # fixed-point softmax and layer norm, with their error bounds
├── quant.py                  # rounding modes, fixed-point requantisation
├── exceptions.py
├── ir/                       # IntType, IRNode, IRGraph; dag.py: beat dependencies, FIFO depths
├── frontend/                 # QONNX → IRGraph
├── operators/                # VHDL of every stage: linear, window, merge, activations, recurrent, transformer
├── backend/vhdl/             # IRGraph → {filename: VHDL}, top level
└── testing/                  # make_mlp / make_cnn, reference model, testbench, GHDL runner

docs/dataflow_design.md       # architecture of the generated hardware
examples/                     # notebooks and the MNIST example
benchmarks/                   # calibration data and saved benchmark runs
tests/                        # pytest suite
vivado_api/                   # REST service for Vivado synthesis
```

## Version

`digitalify.__version__` is `MAJOR.MINOR.N`. `MAJOR.MINOR` comes from the latest git tag `vMAJOR.MINOR`, and `N` counts the commits since that tag, so every commit has its own version; uncommitted changes add `+dirty`. The version is written in the header of every generated VHDL file, in saved plans (`digitalify_version`) and in benchmark reports.

## License

MIT
