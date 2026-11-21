"""Tensor-core W4A16 and measured per-device, per-shape dispatch."""
from threading import Lock
from statistics import median

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _matrix(W, S, X, Y, N: tl.constexpr, K: tl.constexpr, M, scale,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        col = start * BK + k
        x = tl.load(X + m[:, None] * K + col[None, :],
                    (m[:, None] < M) & (col[None, :] < K), 0)
        mask = (n[None, :] < N) & (col[:, None] < K)
        raw = tl.load(W + n[None, :] * (K//2) + col[:, None]//2, mask, 0)
        bits = (raw >> (4 * (col[:, None] % 2))) & 15
        mag = (bits & 7).to(tl.int32)
        value = tl.where(mag < 2, mag * 0.5, (1 + (mag & 1) * 0.5) * tl.exp2((mag//2 - 1).to(tl.float32)))
        scale_bits = tl.load(S + n[None, :] * (K//16) + col[:, None]//16, mask, 0)
        local = scale_bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        weight = tl.where(bits >= 8, -value, value) * local
        acc += tl.dot(x, weight.to(x.dtype))
    tl.store(Y + m[:, None] * N + n[None, :], acc * scale, (m[:, None] < M) & (n[None, :] < N))


def matmul(w, s, x, scale):
    m, k = x.shape
    n = w.shape[0]
    y = x.new_empty((m, n))
    _matrix[(triton.cdiv(m, 16), triton.cdiv(n, 32))](w, s.view(torch.uint8), x, y, n, k, m, scale, 16, 32, 32)
    return y


_routes = {}
_lock = Lock()

def _measure(call, args):
    samples = []
    for _ in range(7):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        call(*args)
        end.record()
        samples.append((begin, end))
    samples[-1][1].synchronize()
    return median(begin.elapsed_time(end) for begin, end in samples)


def adaptive(w, s, x, scale, gemv):
    if x.dtype == torch.float32:
        return _row_tiles(w, s, x, scale, gemv)
    with torch.cuda.device(x.device):
        key = (x.device, x.dtype, x.shape, w.shape, w.data_ptr() % 16)
        route = _routes.get(key)
        if route is None:
            with _lock:
                route = _routes.get(key)
                if route is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("warm this projection shape before CUDA Graph capture")
                    def tiled_gemv(weights, scales, activation, global_scale):
                        return _row_tiles(weights, scales, activation, global_scale, gemv)
                    candidates = (tiled_gemv, matmul)
                    for call in candidates:
                        call(w, s, x, scale)
                    times = [_measure(call, (w, s, x, scale)) for call in candidates]
                    route = candidates[times.index(min(times))]
                    _routes[key] = route
        return route(w, s, x, scale)


def _row_tiles(w, s, x, scale, gemv):
    result = [gemv(w, s, batch, scale) for batch in x.split(8)]
    return result[0] if len(result) == 1 else torch.cat(result)
