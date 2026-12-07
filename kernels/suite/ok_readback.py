import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * n_cols
    off = tl.arange(0, BLOCK_SIZE)
    m = -float("inf")
    for start in range(0, n_cols, BLOCK_SIZE):
        x = tl.load(x_ptr + base + start + off, mask=start + off < n_cols, other=-float("inf"))
        m = tl.maximum(m, tl.max(x, axis=0))
    s = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        x = tl.load(x_ptr + base + start + off, mask=start + off < n_cols, other=-float("inf"))
        e = tl.exp(x - m)
        s += tl.sum(e, axis=0)
        tl.store(y_ptr + base + start + off, e, mask=start + off < n_cols)
    for start in range(0, n_cols, BLOCK_SIZE):
        e = tl.load(y_ptr + base + start + off, mask=start + off < n_cols)
        tl.store(y_ptr + base + start + off, e / s, mask=start + off < n_cols)


def softmax(x):
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    softmax_kernel[(M,)](x, y, N, BLOCK_SIZE=16)
    return y
