# Fused GDN forward

A scalar-gate Gated Delta Network (GDN) using the existing C77 two-kernel
organization. The public interface matches `opt_gdn`:

```python
from opt_gdn_v2.opt_gdn import gdn_forward

output = gdn_forward(q, k, v, g, beta)
```

| Tensor | Shape | Dtype |
| --- | --- | --- |
| q, k | `[B, H, S, 128]` | FP16 |
| v, output | `[B, H, S, 128]` | FP16 |
| g | `[B, H, S]` | FP32 |
| beta | `[B, H, S]` | FP16 |

Inputs must be contiguous on the same NPU, with positive B/H/S and S divisible
by 64. The initial state is zero; the interface returns only output. Q is
unscaled. For a state stored as `[K, V]`, the token recurrence is:

```text
H_decay = exp(g_t) * H
H = H_decay + beta_t * outer(k_t, v_t - k_t @ H_decay)
o_t = q_t @ H
```

The first kernel fuses scalar cumsum, plain QK/KK, gated causal scores, the
block inverse and WY transforms. The second fuses sequential state updates
and output. Public tensors use BHSD throughout. Live state, raw scores and
inverse calculations use FP32; Cube operands and output use FP16. Internal
chunks contain 64 tokens, independently of the reference's chunk size.

## Validation

Reuse the existing GDN test from the repository root:

```bash
python3 examples/linear_attention_and_rnn/opt_gdn_full.py
```

The test runs both the original six-stage implementation and this fused
implementation using the same inputs, `test_configs`, `ref_seq_gdn` oracle and
`rtol=atol=1e-3`. Reference:
[TileLang-Ascend opt_gdn_full.py](https://github.com/tile-ai/tilelang-ascend/blob/24d0bc21f1ca896616a6b6dcf12e421a8e005c24/examples/linear_attention_and_rnn/opt_gdn_full.py).

On NPU3 (Ascend 910B, CANN 9.0.0), the original case and the long-sequence
performance case both pass. Ten supplementary checks cover five shapes with
seeds 0 and 17, using the same input construction, oracle and tolerances:

| BHSD shape | Coverage | Maximum absolute error |
| --- | --- | --- |
| `[1, 2, 1024, 128]` | Original opt_gdn case | `0.00048828125` |
| `[1, 8, 4096, 128]` | Long sequence | `0.00048828125` |
| `[1, 1, 64, 128]` | Single chunk, partial task group | `0.000244140625` |
| `[1, 3, 128, 128]` | Partial task group | `0.00048828125` |
| `[2, 3, 192, 128]` | Batch/head mapping, three chunks | `0.00048828125` |
| `[1, 32, 192, 128]` | Two head slots per block | `0.00048828125` |
| `[1, 64, 128, 128]` | Four head slots per block | `0.00048828125` |

Both fused kernels also complete memcheck and racecheck on `[1,2,1024,128]`
and `[1,32,128,128]`, covering the single-head and multiple-head-slot paths.
The target kernels report zero memory-access or race errors. Memcheck reports
register-restoration warnings for FFTS_BASE_ADDR, VECTOR_MASK and CTRL; the
toolchain also emits instrumentation warnings. These runs are not warning-free.
Init/sync checks are not evaluated.

## Performance comparison

Same physical NPU1 on NPU3, FP16 inputs, fixed official six-stage reference
above (C=128), previous fused implementation and optimized fused implementation
(C=64). All three pass the original `rtol=atol=1e-3` correctness check on both
performance cases.

| BHSD | Official | Previous fused | Optimized fused | Time reduction vs previous / official |
| --- | --- | --- | --- | --- |
| `[1, 2, 1024, 128]` | 124.062 us | 141.434 us | 108.252 us | 23.5% / 12.7% |
| `[1, 8, 4096, 128]` | 721.956 us | 652.374 us | 499.751 us | 23.4% / 30.8% |

Times are medians of ten warmed profiler captures per implementation, with
alternating measurement order. Each sample sums every device kernel in one
call, including the official initialization casts. CPU execution, H2D copies,
compilation and idle intervals between kernels are excluded. Constants are
cached. All expected device stages and complete-call markers were verified.
These results cover the two shapes above; they do not establish a speedup for
every supported shape.

The optimized version uses a six-step vector prefix scan, full-tile gate/score
operations, direct Q/K score loads and larger state-update transfers. Blocks
with one live head use a full-width state-update MMA; multiple head slots keep
the split update. Launch grids account for the number of useful tasks on the
20-Cube-core device. The two-kernel organization and numerical tolerance remain
unchanged.

## License

MIT License

Copyright (c) 2026 Ascend Kernel Agent contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
