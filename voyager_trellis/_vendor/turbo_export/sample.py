"""Trilinear sampling of TRELLIS.2's sparse attribute voxels (replaces FlexGEMM grid_sample_3d in the export).

Same semantics as FlexGEMM's trilinear mode: voxel v has its centre at v + 0.5 (grid units); the 8 neighbours of a
query point get weights prod(1 - |v + 0.5 - p|); missing (empty) voxels get weight 0 and the result is normalised by
the sum of the remaining weights. Lookup is a sorted-key table + torch.searchsorted (no hashmap kernels, no Triton
autotune), so a few million queries take milliseconds. Points with no occupied neighbour fall back to the nearest
occupied voxel within `fallback_radius` voxels (FlexGEMM returns 0 = black there).
"""
import torch

_CORNERS = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.long)


class SparseVolume:
    def __init__(self, coords: torch.Tensor, feats: torch.Tensor, shape):
        """coords (L, 3) int voxel coords, feats (L, C), shape: spatial (X, Y, Z)."""
        self.dev = feats.device
        self.shape = torch.tensor(list(shape)[-3:], dtype=torch.long, device=self.dev)
        c = coords.to(self.dev).long()
        key = self._key(c)
        self.keys, order = torch.sort(key)
        self.feats = feats.float()[order]
        self.coords = c[order]

    def _key(self, c):
        X, Y, Z = (int(s) for s in self.shape)
        return (c[:, 0] * Y + c[:, 1]) * Z + c[:, 2]

    def lookup(self, c: torch.Tensor) -> torch.Tensor:
        """(M, 3) long voxel coords -> (M,) index into feats, -1 where empty / out of bounds."""
        inb = ((c >= 0) & (c < self.shape)).all(1)
        k = self._key(c.clamp_min(0))
        pos = torch.searchsorted(self.keys, k).clamp_max(self.keys.numel() - 1)
        hit = inb & (self.keys[pos] == k)
        return torch.where(hit, pos, torch.full_like(pos, -1))

    def trilinear(self, p: torch.Tensor, chunk: int = 1 << 22, fallback_radius: int = 2) -> torch.Tensor:
        """p (M, 3) float query points in grid units -> (M, C)."""
        out = torch.empty(p.shape[0], self.feats.shape[1], device=self.dev)
        corners = _CORNERS.to(self.dev)
        for s in range(0, p.shape[0], chunk):
            q = p[s:s + chunk].float()
            b = torch.floor(q - 0.5).long()                                    # lower neighbour
            n = b[:, None, :] + corners[None]                                  # (m, 8, 3)
            w = (1 - (n.float() + 0.5 - q[:, None, :]).abs()).clamp_min(0).prod(-1)
            idx = self.lookup(n.view(-1, 3)).view(-1, 8)
            w = torch.where(idx >= 0, w, torch.zeros_like(w))
            f = self.feats[idx.clamp_min(0)]                                   # (m, 8, C)
            ws = w.sum(1, keepdim=True)
            o = (f * w[..., None]).sum(1) / ws.clamp_min(1e-12)
            miss = torch.nonzero(ws.squeeze(1) <= 0).squeeze(1)
            if miss.numel() and fallback_radius > 0:
                o[miss] = self.nearest(q[miss], fallback_radius)
            out[s:s + chunk] = o
        return out

    def nearest(self, q: torch.Tensor, radius: int) -> torch.Tensor:
        """Nearest occupied voxel centre within `radius` voxels (L-inf box search); 0 if none."""
        r = torch.arange(-radius, radius + 1, device=self.dev)
        box = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).view(-1, 3)
        out = torch.zeros(q.shape[0], self.feats.shape[1], device=self.dev)
        for s in range(0, q.shape[0], 1 << 16):
            qq = q[s:s + (1 << 16)]
            c = torch.floor(qq).long()[:, None, :] + box[None]
            idx = self.lookup(c.view(-1, 3)).view(c.shape[0], -1)
            d = ((c.float() + 0.5 - qq[:, None, :]) ** 2).sum(-1)
            d = torch.where(idx >= 0, d, torch.full_like(d, float("inf")))
            j = d.argmin(1)
            bi = idx.gather(1, j[:, None]).squeeze(1)
            out[s:s + qq.shape[0]] = torch.where((bi >= 0)[:, None], self.feats[bi.clamp_min(0)], 0.0)
        return out
