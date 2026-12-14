import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * n_cols
    m = -float("inf")
    s = 0.0
    for start in range(0, n_cols - BLOCK_SIZE, BLOCK_SIZE):
        off = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + base + off, mask=off < n_cols, other=-float("inf"))
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    for start in range(0, n_cols, BLOCK_SIZE):
        off = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + base + off, mask=off < n_cols, other=-float("inf"))
        tl.store(y_ptr + base + off, tl.exp(x - m) / s, mask=off < n_cols)


def softmax(x):
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    softmax_kernel[(M,)](x, y, N, BLOCK_SIZE=16)
    return y
