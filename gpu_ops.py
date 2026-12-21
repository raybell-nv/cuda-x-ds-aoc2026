"""Lazily build CuPy's fused array expressions, without hand-written CUDA."""

from functools import cache
from types import SimpleNamespace


@cache
def kernels():
    import cupy as cp

    @cp.fuse()
    def crossings(a, b):
        return (a <= b).sum(dtype=cp.int64)

    @cp.fuse()
    def last_color(x):
        return (x - cp.uint8(1)).min()

    @cp.fuse()
    def corners(a, b, c, d):
        return cp.bitwise_count(a & b & c & d).sum(dtype=cp.int64)

    @cp.fuse()
    def squares(a, b, c, d):
        return (a & b & c & d).sum(dtype=cp.int64)

    @cp.fuse()
    def square_hits(a, b, c, d):
        return a & b & c & d

    @cp.fuse()
    def digit_step(x, z, base, old, new, place, nonzero):
        q = x // base
        digit = x - q * base
        hit = (digit == old) & ((nonzero == 0) | (x > 0))
        return q, z + cp.where(hit, new, digit) * place

    @cp.fuse()
    def arithmetic(x, mul, add, div):
        return (x * mul + add) // div

    @cp.fuse()
    def blocks(q):
        n = (cp.sqrt(2.0 * q + 0.25) + 0.5).astype(cp.int64)
        u = n.astype(cp.uint64)
        before = (u * (u - cp.uint64(1)) >> cp.uint64(1)).astype(cp.int64)
        offset = q - before
        return n - (offset < 0) + (offset >= n)

    @cp.fuse()
    def before(n):
        u = n.astype(cp.uint64)
        return (u * (u - cp.uint64(1)) >> cp.uint64(1)).astype(cp.int64)

    @cp.fuse()
    def barcode_key(row, width, period, position, start):
        return (row * width + period) * width + (position - start) % (period + 1)

    return SimpleNamespace(
        crossings=crossings,
        last_color=last_color,
        corners=corners,
        squares=squares,
        square_hits=square_hits,
        digit_step=digit_step,
        arithmetic=arithmetic,
        blocks=blocks,
        before=before,
        barcode_key=barcode_key,
    )
