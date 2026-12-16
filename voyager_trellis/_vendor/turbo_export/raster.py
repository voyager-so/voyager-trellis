"""Small pure-PyTorch triangle rasteriser (no nvdiffrast). Used for the UV-space texture bake and for eval renders.

Coverage rule: a pixel is covered when its centre (i + 0.5, j + 0.5) lies inside the triangle (same as nvdiffrast's
standard rasterisation). Each covered pixel gets one owner: the nearest triangle when depths are given, otherwise
the lowest face index. Work is vectorised over (triangle, bbox pixel) candidates, chunked to bound memory.
"""
import torch


def rasterize(xy: torch.Tensor, faces: torch.Tensor, H: int, W: int, depth: torch.Tensor = None,
              max_candidates: int = 1 << 25):
    """xy: (V, 2) pixel coordinates (x right, y down; pixel (i, j) has its centre at (i + .5, j + .5)).
    faces: (F, 3) int. depth: optional (V,) per-vertex depth (smaller = nearer; must be > 0 for the packing).
    -> face_id (H, W) int64 (-1 = empty), bary (H, W, 3) float32 (zeros where empty)."""
    dev = xy.device
    faces = faces.long()
    T = xy.float()[faces]                                          # (F, 3, 2)
    lo = torch.ceil(T.min(1).values - 0.5)
    hi = torch.floor(T.max(1).values - 0.5)
    lo[:, 0].clamp_(0, W - 1); lo[:, 1].clamp_(0, H - 1)
    hi[:, 0].clamp_(-1, W - 1); hi[:, 1].clamp_(-1, H - 1)
    nx = (hi[:, 0] - lo[:, 0] + 1).clamp_min(0).long()
    ny = (hi[:, 1] - lo[:, 1] + 1).clamp_min(0).long()
    cnt = nx * ny
    # signed doubled area; skip degenerate triangles
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    live = torch.nonzero((cnt > 0) & (area.abs() > 1e-12)).squeeze(1)
    best = torch.full((H * W,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=dev)
    if live.numel() == 0:
        return torch.full((H, W), -1, dtype=torch.int64, device=dev), torch.zeros(H, W, 3, device=dev)
    csum = torch.cumsum(cnt[live], 0)
    start = 0
    while start < live.numel():
        base = csum[start - 1] if start > 0 else torch.zeros((), dtype=torch.int64, device=dev)
        end = int(torch.searchsorted(csum, base + max_candidates, right=True))
        end = max(end, start + 1)
        fl = live[start:end]
        cn = cnt[fl]
        fi = torch.repeat_interleave(torch.arange(fl.numel(), device=dev), cn)
        off = torch.cumsum(cn, 0) - cn
        loc = torch.arange(fi.numel(), device=dev) - off[fi]
        f = fl[fi]
        nxf = nx[f]
        px = lo[f, 0] + (loc % nxf).float() + 0.5
        py = lo[f, 1] + torch.div(loc, nxf, rounding_mode="floor").float() + 0.5
        l = _bary(T[f], px, py, area[f])
        inside = (l >= -1e-7).all(1)
        f, l = f[inside], l[inside]
        pix = (py[inside].long() * W + px[inside].long())
        if depth is not None:
            z = (l * depth.float()[faces[f]]).sum(1).clamp_min(0)
            key = (z.view(torch.int32).long() << 32) | f          # positive float bits sort like the floats
        else:
            key = f
        best.scatter_reduce_(0, pix, key, reduce="amin")
        start = end
    covered = best != torch.iinfo(torch.int64).max
    fid = torch.full((H * W,), -1, dtype=torch.int64, device=dev)
    fid[covered] = best[covered] & 0xFFFFFFFF if depth is not None else best[covered]
    bary = torch.zeros(H * W, 3, device=dev)
    idx = torch.nonzero(covered).squeeze(1)
    if idx.numel():
        f = fid[idx]
        px = (idx % W).float() + 0.5
        py = torch.div(idx, W, rounding_mode="floor").float() + 0.5
        bary[idx] = _bary(T[f], px, py, area[f]).clamp_min(0)
        bary[idx] /= bary[idx].sum(1, keepdim=True).clamp_min(1e-12)
    return fid.view(H, W), bary.view(H, W, 3)


def _bary(T, px, py, area):
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    w0 = (b[:, 0] - px) * (c[:, 1] - py) - (b[:, 1] - py) * (c[:, 0] - px)
    w1 = (c[:, 0] - px) * (a[:, 1] - py) - (c[:, 1] - py) * (a[:, 0] - px)
    w2 = (a[:, 0] - px) * (b[:, 1] - py) - (a[:, 1] - py) * (b[:, 0] - px)
    return torch.stack([w0, w1, w2], 1) / area[:, None]
