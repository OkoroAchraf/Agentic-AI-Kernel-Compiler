import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * n_cols
    off = tl.arange(0, BLOCK_SIZE)
    mask = off < n_cols
    x = tl.load(x_ptr + base + off, mask=mask, other=-float("inf"))
    e = tl.exp(x - tl.max(x, axis=0))
    s = tl.sum(e.to(tl.float16), axis=0).to(tl.float32)
    y = e / s
    tl.store(y_ptr + base + off, y, mask=off < n_cols)


def softmax(x):
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    softmax_kernel[(M,)](x, y, N, BLOCK_SIZE=triton.next_power_of_2(N))
    return y
