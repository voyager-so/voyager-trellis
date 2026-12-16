"""Tiny torch preview renderer (no OpenGL, no extra deps): point-splat z-buffer with Lambert shading.

Kept identical in packages/voyager-trellis/voyager_trellis/render.py and
packages/comfyui-voyager-trellis/render.py (the node pack must not depend on the pip package).

All functions take vertices in the glTF frame (Y up, +Z towards the default camera), roughly in [-0.5, 0.5].
"""
import math

import torch


def _rotation(azim, elev, device):
    a, e = math.radians(azim), math.radians(elev)
    ry = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = torch.tensor([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return (rx @ ry).to(device)


def vertex_normals(V, F):
    V, F = V.float(), F.long()
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    N = torch.zeros_like(V)
    for k in range(3):
        N.index_add_(0, F[:, k], fn)
    return torch.nn.functional.normalize(N, dim=1, eps=1e-12)


@torch.no_grad()
def render_mesh(V, F=None, colors=None, size=256, azim=35.0, elev=20.0, bg=0.94, device=None):
    """V [N,3] (Y up), F [M,3] or None, colors [N,3] sRGB 0..1 or None -> float image [size, size, 3] in 0..1."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    img = torch.full((size * size, 3), float(bg), device=device)
    if V is None or V.shape[0] == 0:
        return img.view(size, size, 3).cpu()
    V = V.to(device).float()
    R = _rotation(azim, elev, device)
    P = V @ R.T
    N = None
    if F is not None and F.numel() > 0:
        N = vertex_normals(V, F.to(device)) @ R.T
    lo, hi = P.min(0).values, P.max(0).values
    c = (lo + hi) / 2
    s = size * 0.88 / (hi - lo)[:2].max().clamp(min=1e-6)
    u = ((P[:, 0] - c[0]) * s + size / 2).long().clamp(0, size - 1)
    v = (size / 2 - (P[:, 1] - c[1]) * s).long().clamp(0, size - 1)
    idx = v * size + u
    z = P[:, 2]
    zb = torch.full((size * size,), -1e9, device=device).scatter_reduce_(0, idx, z, reduce="amax")
    vis = z >= zb[idx]
    base = colors.to(device).float()[vis, :3].clamp(0, 1) if colors is not None else \
        torch.tensor([0.74, 0.75, 0.78], device=device).expand(int(vis.sum()), 3)
    if N is not None:
        n = N[vis]
        n = n * torch.where(n[:, 2:3] < 0, -1.0, 1.0)  # two-sided
        L = torch.nn.functional.normalize(torch.tensor([0.35, 0.6, 1.0], device=device), dim=0)
        shade = 0.28 + 0.72 * (n @ L).clamp(min=0)[:, None]
    else:
        zz = z[vis]
        shade = (0.45 + 0.55 * (zz - zz.min()) / (zz.max() - zz.min() + 1e-6))[:, None]
    img[idx[vis]] = base * shade
    return img.view(size, size, 3).cpu()


def grid(tiles, labels=None, cols=5, pad=4, bg=1.0):
    """tiles: list of [h, w, 3] float -> [H, W, 3] float grid; labels drawn with PIL when available."""
    if not tiles:
        return torch.ones(64, 64, 3)
    h, w = tiles[0].shape[:2]
    cols = max(1, min(cols, len(tiles)))
    rows = (len(tiles) + cols - 1) // cols
    out = torch.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), float(bg))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (w + pad):pad + c * (w + pad) + w] = t
    if labels:
        try:
            import numpy as np
            from PIL import Image, ImageDraw
            im = Image.fromarray((out.numpy() * 255).astype(np.uint8))
            d = ImageDraw.Draw(im)
            for i, lab in enumerate(labels):
                r, c = divmod(i, cols)
                d.text((pad + c * (w + pad) + 6, pad + r * (h + pad) + 4), str(lab), fill=(40, 40, 40))
            out = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0)
        except Exception:  # noqa: BLE001 - labels are cosmetic
            pass
    return out
