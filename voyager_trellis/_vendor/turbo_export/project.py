"""Closest-point queries on a triangle mesh with NVIDIA Warp (Apache-2.0): replaces CuMesh's vendored cuBVH
(NVIDIA non-commercial) for (a) the narrow-band UDF of the dual-contouring remesh and (b) projecting texels of the
simplified mesh back onto the full-resolution decoded surface before attribute sampling.

`WarpBVH.unsigned_distance` mirrors cuBVH's signature: (distances, face_id, uvw) with point = sum(uvw_i * v_i).
"""
import torch

_KERNEL = None


def _wp():
    import warp as wp
    if not getattr(_wp, "_init", False):
        wp.config.quiet = True
        wp.init()
        _wp._init = True
    return wp


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        wp = _wp()

        @wp.kernel
        def closest(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), max_dist: float, out_d: wp.array(dtype=float),
                    out_f: wp.array(dtype=wp.int32), out_uvw: wp.array(dtype=wp.vec3)):
            tid = wp.tid()
            p = pts[tid]
            q = wp.mesh_query_point_no_sign(mesh, p, max_dist)
            if q.result:
                cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
                out_d[tid] = wp.length(cp - p)
                out_f[tid] = q.face
                out_uvw[tid] = wp.vec3(q.u, q.v, 1.0 - q.u - q.v)
            else:
                out_d[tid] = max_dist
                out_f[tid] = -1
                out_uvw[tid] = wp.vec3(0.0, 0.0, 0.0)
        _KERNEL = closest
    return _KERNEL


def _stream(dev):
    """Run warp work on torch's current stream so no extra synchronisation is needed."""
    wp = _wp()
    import contextlib
    if dev.type != "cuda":
        return contextlib.nullcontext()
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev)))


class WarpBVH:
    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor, max_dist: float = 2.0):
        wp = _wp()
        self.dev = vertices.device
        self.wdev = wp.device_from_torch(self.dev)
        self.V = vertices.float().contiguous()
        self.F = faces.int().contiguous()
        self.max_dist = max_dist
        kw = {}
        if self.wdev.is_cuda:
            kw["bvh_constructor"] = "lbvh"  # built on the GPU
        with _stream(self.dev):
            try:
                self.mesh = wp.Mesh(points=wp.from_torch(self.V, dtype=wp.vec3),
                                    indices=wp.from_torch(self.F.view(-1), dtype=wp.int32), **kw)
            except TypeError:  # older warp without bvh_constructor
                self.mesh = wp.Mesh(points=wp.from_torch(self.V, dtype=wp.vec3),
                                    indices=wp.from_torch(self.F.view(-1), dtype=wp.int32))

    def unsigned_distance(self, positions: torch.Tensor, return_uvw: bool = False):
        wp = _wp()
        p = positions.float().contiguous().to(self.dev)
        shp = p.shape[:-1]
        p = p.view(-1, 3)
        n = p.shape[0]
        d = torch.empty(n, device=self.dev)
        f = torch.empty(n, dtype=torch.int32, device=self.dev)
        uvw = torch.empty(n, 3, device=self.dev)
        if n:
            with _stream(self.dev):
                wp.launch(_kernel(), dim=n, device=self.wdev,
                          inputs=[self.mesh.id, wp.from_torch(p, dtype=wp.vec3), float(self.max_dist)],
                          outputs=[wp.from_torch(d), wp.from_torch(f), wp.from_torch(uvw, dtype=wp.vec3)])
        return d.view(shp), f.long().view(shp), (uvw.view(*shp, 3) if return_uvw else None)

    def closest_point(self, positions: torch.Tensor):
        """-> (closest points (M, 3), face_id (M,), valid mask (M,))."""
        _, f, uvw = self.unsigned_distance(positions, return_uvw=True)
        ok = f >= 0
        tri = self.V[self.F[f.clamp_min(0)].long()]
        cp = (tri * uvw[..., None]).sum(-2)
        return torch.where(ok[:, None], cp, positions.float()), f, ok
