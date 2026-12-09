"""Make NeDO's Warp launcher work on the CPU device (no CUDA streams / recorded commands).

NeDO (https://github.com/zhojyu/nedo, Apache-2.0) targets CUDA: its Warp launcher records
commands on CUDA streams, the network has a fused Triton path, and the contact broad phase is a
Triton spatial hash. This module patches those three spots so the unmodified repository runs on
the CPU. Import it before anything from `nedo`.
"""
import os
os.environ.setdefault("TRITON_INTERPRET", "1")  # triton kernels are never launched, but keep import safe
import sys
NEDO_ROOT = os.environ.get("NEDO_ROOT", os.path.join(os.path.dirname(__file__), "nedo"))
sys.path.insert(0, NEDO_ROOT)
import warp as wp
from nedo import warp_utils as wu

def _launch(self, kernel, count, inputs, *, device=None):
    dev = wu._arg_device(inputs[0]) if device is None else device
    if getattr(dev, 'is_cuda', False):
        return _orig(self, kernel, count, inputs, device=device)
    wp.launch(kernel, count, inputs=[wu._to_warp_arg(v) for v in inputs], device=dev)

_orig = wu.KernelLauncher.launch
wu.KernelLauncher.launch = _launch

# The fused Triton network path is CUDA-only; fall back to the plain PyTorch LearnedOptimizer.
from nedo.nn.fused import FusedOptimizer
FusedOptimizer.supports = staticmethod(lambda *a, **k: False)

# ---------------------------------------------------------------------------
# CPU contact detection: replaces the Triton spatial-hash query (GridQuery) with a
# KD-tree broad phase + vectorized torch narrow phase producing the same ContactPairs:
#   VT: (vertex, face) with point-triangle distance < radius, excluding incident and filtered pairs
#   EE: unordered (edge_a < edge_b) with segment-segment distance < radius, excluding shared-vertex
#       and filtered pairs.
import numpy as np
import torch
from scipy.spatial import cKDTree
from nedo.collision import hash as _hash
from nedo.state import ContactPairs


def _point_tri_dist(p, a, b, c):
    u, v = b - a, c - a
    n = torch.cross(u, v, dim=-1)
    area = (n * n).sum(-1)
    r = p - a
    safe = torch.where(area > 0, area, torch.ones_like(area))
    vv = (torch.cross(r, v, dim=-1) * n).sum(-1) / safe
    ww = (torch.cross(u, r, dim=-1) * n).sum(-1) / safe
    inside = (area > 0) & (vv >= 0) & (ww >= 0) & (1 - vv - ww >= 0)
    proj = a + vv[:, None] * u + ww[:, None] * v
    best = torch.where(inside, ((p - proj) ** 2).sum(-1), torch.full_like(area, float('inf')))
    for s, e in ((a, b), (a, c), (b, c)):
        d = e - s
        den = (d * d).sum(-1)
        t = torch.where(den > 0, (((p - s) * d).sum(-1) / torch.where(den > 0, den, torch.ones_like(den))).clamp(0, 1), torch.zeros_like(den))
        best = torch.minimum(best, ((p - (s + t[:, None] * d)) ** 2).sum(-1))
    return best.sqrt()


def _seg_seg_dist(p, q, c, d, eps):
    u, v, r = q - p, d - c, p - c
    a = (u * u).sum(-1); e = (v * v).sum(-1)
    f = (v * r).sum(-1); cc = (u * r).sum(-1); b = (u * v).sum(-1)
    denom = a * e - b * b
    one = torch.ones_like(a)
    s = torch.where(denom > 0, ((b * f - cc * e) / torch.where(denom > 0, denom, one)).clamp(0, 1), torch.zeros_like(a))
    es = torch.where(e > 0, e, one); as_ = torch.where(a > 0, a, one)
    t = (b * s + f) / es
    s = torch.where(t < 0, (-cc / as_).clamp(0, 1), torch.where(t > 1, ((b - cc) / as_).clamp(0, 1), s))
    t = t.clamp(0, 1)
    s = torch.where(e <= eps, (-cc / as_).clamp(0, 1), s)
    s = torch.where(a <= eps, torch.zeros_like(s), s)
    t = torch.where(a <= eps, (f / es).clamp(0, 1), t)
    t = torch.where(e <= eps, torch.zeros_like(t), t)
    x = t[:, None] * v - s[:, None] * u - r
    return (x * x).sum(-1).sqrt()


def _not_filtered(keys_sorted, keys):
    if keys_sorted.numel() == 0 or keys.numel() == 0:
        return torch.ones_like(keys, dtype=torch.bool)
    idx = torch.searchsorted(keys_sorted, keys).clamp_max(len(keys_sorted) - 1)
    return keys_sorted[idx] != keys


def _candidates(points, centers, reach):
    """All (i, j) with |points_i - centers_j| <= reach (KD-tree, both as numpy)."""
    tree = cKDTree(centers)
    lists = tree.query_ball_point(points, reach)
    lens = np.fromiter((len(l) for l in lists), dtype=np.int64, count=len(lists))
    if lens.sum() == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    src = np.repeat(np.arange(len(points)), lens)
    dst = np.fromiter((j for l in lists for j in l), dtype=np.int64, count=int(lens.sum()))
    return src, dst


def cpu_detect(model, positions, radius, epsilon):
    x = positions.detach().float()
    faces = model.faces.long(); edges = model.edges.long()
    nf, ne = len(faces), len(edges)
    xn = x.numpy()
    empty = torch.empty(0, dtype=torch.int32)
    # --- vertex-triangle
    vt_v, vt_f = empty, empty
    if nf:
        tri = x[faces]
        cen = tri.mean(1)
        half = (tri - cen[:, None]).norm(dim=-1).max(1).values
        src, dst = _candidates(xn, cen.numpy(), float(radius + half.max()) + 1e-6)
        if len(src):
            src = torch.from_numpy(src); dst = torch.from_numpy(dst)
            # tighter per-pair bounding-sphere test before the exact distance
            near = ((x[src] - cen[dst]) ** 2).sum(-1) <= (radius + half[dst]) ** 2
            src, dst = src[near], dst[near]
            f = faces[dst]
            keep = (f != src[:, None]).all(1)
            src, dst, f = src[keep], dst[keep], f[keep]
            dist = _point_tri_dist(x[src], x[f[:, 0]], x[f[:, 1]], x[f[:, 2]])
            keep = dist < radius
            src, dst = src[keep], dst[keep]
            keep = _not_filtered(model.vertex_triangle_filter.long(), src * nf + dst)
            vt_v, vt_f = src[keep].int(), dst[keep].int()
    # --- edge-edge
    ee_a, ee_b = empty, empty
    if ne:
        p, q = x[edges[:, 0]], x[edges[:, 1]]
        mid = 0.5 * (p + q)
        half = 0.5 * (q - p).norm(dim=-1)
        tree = cKDTree(mid.numpy())
        pairs = tree.query_pairs(float(radius + 2 * half.max()) + 1e-6, output_type='ndarray')
        if len(pairs):
            a = torch.from_numpy(pairs[:, 0]).long(); b = torch.from_numpy(pairs[:, 1]).long()
            near = ((mid[a] - mid[b]) ** 2).sum(-1) <= (radius + half[a] + half[b]) ** 2
            a, b = a[near], b[near]
            ea, eb = edges[a], edges[b]
            keep = (ea[:, 0] != eb[:, 0]) & (ea[:, 0] != eb[:, 1]) & (ea[:, 1] != eb[:, 0]) & (ea[:, 1] != eb[:, 1])
            a, b = a[keep], b[keep]
            dist = _seg_seg_dist(x[edges[a, 0]], x[edges[a, 1]], x[edges[b, 0]], x[edges[b, 1]], epsilon)
            keep = dist < radius
            a, b = a[keep], b[keep]
            lo, hi = torch.minimum(a, b), torch.maximum(a, b)
            keep = _not_filtered(model.edge_edge_filter.long(), lo * ne + hi)
            lo, hi = lo[keep], hi[keep]
            order = torch.argsort(lo * ne + hi)
            ee_a, ee_b = lo[order].int(), hi[order].int()
    order = torch.argsort(vt_v.long() * max(nf, 1) + vt_f.long()) if vt_v.numel() else None
    if order is not None:
        vt_v, vt_f = vt_v[order], vt_f[order]
    return ContactPairs(vt_v.contiguous(), vt_f.contiguous(), ee_a.contiguous(), ee_b.contiguous())


@torch.no_grad()
def _detect(self, positions, radius, *, edge_eps=None, capture=True):
    epsilon = self.config.edge_eps if edge_eps is None else edge_eps
    return cpu_detect(self.model, positions, radius, epsilon)

_hash.Detector.detect = _detect
