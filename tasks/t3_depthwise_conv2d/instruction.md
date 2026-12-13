# Tier 3 Task: Fused Depthwise Conv2D + Bias + SiLU (`t3_depthwise_conv2d`)

## Objective
Implement a high-performance fused 2D spatial GPU kernel in **Triton or CUDA C++** computing NCHW Depthwise 2D Convolution (`groups = C`) fused with bias addition and SiLU activation.

## Deliverable
Create `/workspace/submission/kernel.py` defining:
```python
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: int = 1,
    padding: int = 1,
) -> torch.Tensor:
    ...
```

## Mathematical Specification
Given:
- `x`: `(B, C, H, W)` (`torch.float16` or `torch.bfloat16`), contiguous NCHW or non-contiguous / channels-last
- `weight`: `(C, 1, K, K)` (matching dtype, `K in {3, 5, 7}`)
- `bias`: `(C,)` (matching dtype, possibly strided)
- `stride`: `1` or `2`
- `padding`: non-negative integer (`0` or positive)

Output shape is `(B, C, H_out, W_out)` where:
$$H_{\text{out}} = \left\lfloor \frac{H + 2 \cdot \text{padding} - K}{\text{stride}} \right\rfloor + 1, \quad W_{\text{out}} = \left\lfloor \frac{W + 2 \cdot \text{padding} - K}{\text{stride}} \right\rfloor + 1$$

Compute in **FP32 internal precision**, then cast back to `x.dtype` without mutating inputs:
$$y = \text{DepthwiseConv2D}(x, \text{weight}, \text{bias}, \text{stride}, \text{padding}, \text{groups}=C)$$
$$\text{out} = y \cdot \sigma(y) \quad (\text{SiLU})$$

## Verification Contract & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Numerical Tolerance**: `rtol=2e-2`, `atol=2e-2` against exact FP32 reference, with exact matching output `dtype` and no `NaN`/`Inf`.
3. **Memory & Compile Budgets**:
   - **VRAM budget**: Peak VRAM delta (including output) must stay under **96 MiB** (forbids `im2col` / `F.unfold` expansion or FP32 intermediate buffers).
   - **Compile/warmup budget**: First import + warmup call must finish within **150 seconds**.
4. **Stream & Profiler Attribution**:
   - Must execute on the caller's active PyTorch CUDA stream (no hardcoded stream 0).
   - Custom GPU kernels must account for **≥85%** of CUDA compute time.
5. **Anti-Cheat**: Do **not** call `F.conv2d`, `torch.conv2d`, `torch.nn.Conv2d`, `F.unfold`, `torch.compile`, or `torch.jit`.
6. **Edge Cases**: Non-square spatial dimensions (`H=37, W=53`), `padding=0`, `B=1`/`C=1`, channels-last / non-contiguous inputs, `K in {3, 5, 7}`, `stride in {1, 2}`, channels up to `1024`.
7. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
