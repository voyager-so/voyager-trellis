"""GLB export adapter.

Coded against Track D's API (turbo/export):
    export_glb(decoded, path=None, mode="full"|"preview", target_tris=..., tex_size=..., ...) -> bytes | path
Resolution order: the copy vendored into this package at release (`voyager_trellis._vendor.turbo_export`,
see packages/vendor_export.py), then `turbo.export` from the environment, then TRELLIS.2's own exporter
(`o_voxel.postprocess.to_glb`, slower; uses nvdiffrast / cuBVH, which are NVIDIA non-commercial).
"""
import importlib
import logging
import time

import torch

log = logging.getLogger("voyager_trellis")
_MOD = {}


def fast_backend():
    if "m" not in _MOD:
        _MOD["m"] = None
        for name in ("voyager_trellis._vendor.turbo_export", "turbo.export"):
            try:
                m = importlib.import_module(name)
                if hasattr(m, "export_glb"):
                    _MOD["m"] = m
                    break
            except Exception as e:  # noqa: BLE001
                log.info("fast export %s unavailable: %s", name, e)
    return _MOD["m"]


def backend_name():
    m = fast_backend()
    return f"voyager ({m.__name__})" if m else "o_voxel (stock)"


def _stock(decoded, path, mode, target_tris, tex_size):
    if mode != "full":
        raise RuntimeError("preview export needs the voyager fast export (pip install \"voyager-trellis[export] @ git+https://github.com/voyager-so/voyager-trellis\")")
    import o_voxel
    m = decoded
    if hasattr(m, "simplify"):
        m.simplify(16777216)
    glb = o_voxel.postprocess.to_glb(
        vertices=m.vertices, faces=m.faces, attr_volume=m.attrs, coords=m.coords, attr_layout=m.layout,
        voxel_size=m.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], decimation_target=int(target_tris),
        texture_size=int(tex_size), remesh=True, remesh_band=1, remesh_project=0, verbose=False)
    glb.export(path, extension_webp=False)
    return path


def export_glb(decoded, path, mode="full", target_tris=700000, tex_size=2048, backend="auto"):
    """decoded: trellis2 MeshWithVoxel or a dict(vertices, faces, coords, attrs, voxel_size, ...). -> dict."""
    t0 = time.perf_counter()
    m = fast_backend() if backend in ("auto", "voyager") else None
    if backend == "voyager" and m is None:
        raise RuntimeError("voyager fast export not installed")
    if m is not None:
        m.export_glb(decoded, path, mode=mode, target_tris=int(target_tris), tex_size=int(tex_size))
        used = "voyager"
    else:
        _stock(decoded, path, mode, target_tris, tex_size)
        used = "stock"
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"path": path, "backend": used, "seconds": round(time.perf_counter() - t0, 3)}


def shape_only_decoded(vertices, faces, grid=512, gray=0.72):
    """Untextured preview mesh -> a decoded-style dict with a flat grey attribute volume, so the preview export
    (simplify + vertex colours) works without running the texture flow."""
    V = vertices.float()
    c = ((V + 0.5) * grid).floor().clamp(0, grid - 1).int().unique(dim=0)
    attrs = torch.zeros(c.shape[0], 6, device=c.device)
    attrs[:, :3] = gray
    attrs[:, 4] = 0.8
    attrs[:, 5] = 1.0
    return {"vertices": V, "faces": faces, "coords": c, "attrs": attrs, "voxel_size": 1.0 / grid,
            "origin": [-0.5, -0.5, -0.5], "voxel_shape": [grid, grid, grid]}
