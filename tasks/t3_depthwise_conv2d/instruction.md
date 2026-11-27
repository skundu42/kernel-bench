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
- `x`: `(B, C, H, W)` (`torch.float16` or `torch.bfloat16`)
- `weight`: `(C, 1, K, K)` (matching dtype, `K in {3, 5, 7}`)
- `bias`: `(C,)` (matching dtype)
- `stride`: `1` or `2`
- `padding`: non-negative integer

Compute in **FP32 internal precision**, then cast back to `x.dtype`:
$$y = \text{DepthwiseConv2D}(x, \text{weight}, \text{bias}, \text{stride}, \text{padding}, \text{groups}=C)$$
$$\text{out} = y \cdot \sigma(y) \quad (\text{SiLU})$$

## Constraints & Rules
1. **Allowed Stack**: Triton (`@triton.jit`) or custom CUDA C++ (`__global__`).
2. **Edge Cases**: Non-square spatial dimensions (`H=37, W=53`), kernel sizes `3x3`, `5x5`, `7x7`, `stride=1` and `stride=2`, channels up to `1024`.
3. **Anti-Cheat**: Do **not** call `F.conv2d`, `torch.conv2d`, `torch.nn.Conv2d`, `torch.compile`, or `torch.jit`.
4. **Local Testing**: Inspect `/workspace/reference.py` and run `python3 /workspace/check_local.py`.
