"""turbo.export: fast, permissively licensed GLB export for TRELLIS.2 decoded outputs (no nvdiffrast / nvdiffrec /
cuBVH). See docs/turbo/export.md.

    from turbo.export import export_glb
    mesh = pipe.run(image)[0]                      # trellis2 MeshWithVoxel (or a dict with the same fields)
    export_glb(mesh, "out.glb")                    # full: remesh, simplify, UV, baked PBR textures
    export_glb(mesh, "prev.glb", mode="preview")   # vertex colours, no UVs/textures (ideation)

Full mode (same steps as o_voxel.postprocess.to_glb with remesh=True, re-implemented):
  hole fill (CuMesh) -> Warp BVH of the decoded mesh -> narrow-band dual-contouring remesh -> simplify to target_tris
  -> UV unwrap (CuMesh clustering + xatlas packing) -> torch UV rasterisation -> project texels onto the decoded surface
  (Warp closest point) -> trilinear attribute sampling (sorted-key sparse lookup) -> GPU push-pull fill -> encode
  (PNG level 1 / nvJPEG) -> GLB.
"""
import time
from concurrent.futures import Future

import numpy as np
import torch

from . import glb as _glb
from .inpaint import push_pull
from .mesh import fill_holes, has_cumesh, remesh_dc, remesh_dc_torch, simplify, uv_unwrap, vertex_normals
from .raster import rasterize
from .sample import SparseVolume

__all__ = ["export_glb", "unpack_decoded"]
DEFAULT_LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}


class _Timer:
    def __init__(self, rec):
        self.rec = rec
        self.t = time.perf_counter()

    def __call__(self, key):
        if self.rec is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.rec[key] = self.rec.get(key, 0.0) + now - self.t
        self.t = now


def unpack_decoded(d, device="cuda"):
    """trellis2 MeshWithVoxel or dict(vertices, faces, coords, attrs, voxel_size[, origin, layout, voxel_shape])."""
    g = (lambda k, default=None: d.get(k, default)) if isinstance(d, dict) else (lambda k, default=None: getattr(d, k, default))
    vs = g("voxel_size")
    vs = float(vs.flatten()[0]) if torch.is_tensor(vs) else float(vs if not isinstance(vs, (list, tuple)) else vs[0])
    origin = g("origin", [-0.5, -0.5, -0.5])
    origin = torch.as_tensor(origin.tolist() if torch.is_tensor(origin) else origin, dtype=torch.float32, device=device)
    # The full voxel grid spans TRELLIS's unit AABB: 1 / voxel_size cells per axis (512 or 1024). NOT voxel_shape:
    # that is the sparse tensor's occupied bounding box (e.g. [943, 904, 1022]) and gives an off-centre,
    # non-power-of-two remesh domain (a bug we hit: holes / lost surface at 1024).
    grid = [int(round(1.0 / vs))] * 3
    coords = g("coords")
    if coords.shape[1] == 4:
        coords = coords[:, 1:]
    return {"V": g("vertices").to(device).float().contiguous(), "F": g("faces").to(device).int().contiguous(),
            "coords": coords.to(device), "attrs": g("attrs").to(device).float(), "voxel_size": vs, "origin": origin,
            "grid": [int(x) for x in grid], "layout": g("layout") or DEFAULT_LAYOUT}


def _srgb_to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_gltf_axes(P):
    """TRELLIS Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y) (same as o_voxel.postprocess.to_glb)."""
    return torch.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)


def export_glb(decoded, path=None, mode="full", target_tris=50000, tex_size=2048, remesh=True, remesh_res=512,
               project=True, tex_format="png", png_level=1, jpeg_quality=90, simplify_backend="auto",
               uv_backend="auto", preview_tris=None, background=False, timings=None, pack_opts=None,
               simplify_opts=None, remesh_backend="auto", use_cumesh=None, precluster=None):
    """Export a TRELLIS.2 decoded mesh to GLB.

    mode: "full" (baked base colour + metallic/roughness textures) or "preview" (simplified mesh with vertex colours;
          no remesh, UVs or textures).
    target_tris: face budget after simplification (preview uses preview_tris or target_tris).
    tex_size: texture resolution (square). tex_format: "png" | "jpg".
    remesh: dual-contouring remesh before simplifying (stock behaviour with remesh=True); remesh_res caps its grid
            resolution (default 512: for 1024 outputs this halves export time with no measurable loss at 50k tris,
            see docs/turbo/export.md; None = the voxel grid's own resolution, like stock). Texture attributes are
            always sampled from the full-resolution voxels.
    project: project texels onto the full-resolution decoded surface before sampling attributes (stock behaviour).
    background: with a path, return a Future that finishes encoding + writing in a thread (textures are ready).
    timings: optional dict that receives per-step seconds (adds cuda syncs).
    pack_opts / simplify_opts: advanced overrides for the xatlas packer / CuMesh simplifier.
    precluster: GPU vertex-clustering pre-pass to ~precluster * target_tris faces before QEM simplification
            (None = off in full mode; preview always uses 8).
    use_cumesh: None = auto-detect; False = behave as if CuMesh were not installed (no hole fill, torch remesh,
            meshoptimizer, box charts + xatlas).
    remesh_backend / simplify_backend / uv_backend: "auto" uses CuMesh when it is installed, else the torch remesh,
            GPU clustering + meshoptimizer, and GPU box charts + xatlas packing (no CUDA extension needed).
    -> GLB bytes, the path, or a Future (background=True).
    """
    tm = _Timer(timings)
    cu = has_cumesh() if use_cumesh is None else (bool(use_cumesh) and has_cumesh())
    if not cu:
        remesh_backend, simplify_backend, uv_backend = "torch", "meshopt", "xatlas"
    with torch.no_grad():
        d = unpack_decoded(decoded)
        tm("unpack")
        V, F = fill_holes(d["V"], d["F"]) if cu else (d["V"], d["F"])
        V, F = V.float().contiguous(), F.int().contiguous()
        tm("fill_holes")
        vol = SparseVolume(d["coords"], d["attrs"], d["grid"])
        tm("volume_index")
        lay = d["layout"]
        if mode == "preview":
            return _preview(d, V, F, vol, lay, preview_tris or target_tris, simplify_backend, path, tm)
        from .project import WarpBVH
        bvh = WarpBVH(V, F)
        tm("bvh_build")
        if remesh:
            res = int(max(d["grid"]))
            if remesh_res:
                res = min(res, int(remesh_res))
            rfn = remesh_dc if remesh_backend == "cumesh" else remesh_dc_torch  # torch DC: same output, ~3x faster
            Vr, Fr = rfn(V, F, bvh, res, center=d["origin"] + 0.5 * d["voxel_size"] * torch.tensor(
                d["grid"], device=V.device, dtype=torch.float32), scale=float(d["voxel_size"] * max(d["grid"])))
            if res < int(max(d["grid"])):
                # a coarser remesh grid offsets the surface by one *coarse* cell (UDF band); move vertices along
                # their closest-point direction to the stock offset of one native voxel
                Vr = _reoffset(Vr, bvh, float(d["voxel_size"]))
            tm("remesh")
        else:
            Vr, Fr = V, F
        Vs, Fs = simplify(Vr, Fr, int(target_tris), backend=simplify_backend, cumesh_opts=simplify_opts,
                          precluster=precluster)
        tm("simplify")
        uv_timings = {} if timings is not None else None
        Vo, Fo, UV, vmap, (Vb, Fb) = uv_unwrap(Vs.float().contiguous(), Fs.int().contiguous(), backend=uv_backend,
                                               tex_size=tex_size, pack_opts=pack_opts, timings=uv_timings)
        Vo, Fo, UV, vmap = Vo.cuda().float(), Fo.cuda().long(), UV.cuda().float(), vmap.cuda().long()
        N = vertex_normals(Vb.cuda().float(), Fb.cuda().long())[vmap]
        tm("uv_unwrap")
        fid, bary = rasterize(UV * tex_size, Fo, tex_size, tex_size)
        mask = fid >= 0
        fv = fid[mask]
        pos = (bary[mask][..., None] * Vo[Fo[fv]]).sum(1)
        tm("uv_rasterize")
        if project:
            pos, _, _ = bvh.closest_point(pos)
            tm("project")
        att = vol.trilinear((pos - d["origin"]) / d["voxel_size"])
        tm("attr_sample")
        C = att.shape[1]
        img = torch.zeros(C, tex_size, tex_size, device=att.device)
        img[:, mask] = att.T
        img = push_pull(img, mask)
        tm("inpaint")
        img8 = (img.clamp(0, 1) * 255 + 0.5).to(torch.uint8)
        base = img8[lay["base_color"]].permute(1, 2, 0).contiguous()
        mr = torch.stack([torch.zeros_like(img8[0]), img8[lay["roughness"]][0], img8[lay["metallic"]][0]], -1).contiguous()
        geo = (_to_gltf_axes(Vo).cpu().numpy(), Fo.int().cpu().numpy(), _to_gltf_axes(N).cpu().numpy(), UV.cpu().numpy())
        tm("pack")
        fmt = {"tex_format": tex_format, "png_level": png_level, "jpeg_quality": jpeg_quality}
        if tex_format in ("jpg", "jpeg"):
            futs = _glb.encode_images_async([base, mr], fmt="jpg", png_level=png_level, jpeg_quality=jpeg_quality)
        else:
            futs = _glb.encode_images_async([base.cpu(), mr.cpu()], fmt="png", png_level=png_level)
    def finish():
        imgs = [f.result() for f in futs]
        P, Fi, Nn, U = geo
        data = _glb.build_glb(P, Fi, normals=Nn, uvs=U, images=imgs, double_sided=not remesh)
        if path:
            with open(path, "wb") as fh:
                fh.write(data)
            return path
        return data
    if background:
        tm("handoff")
        fut = Future()
        def run():
            try:
                fut.set_result(finish())
            except Exception as e:  # noqa: BLE001
                fut.set_exception(e)
        _glb._POOL.submit(run)
        return fut
    out = finish()
    tm("encode_write")
    if timings is not None:
        timings["_meta"] = {"faces": int(Fo.shape[0]), "verts": int(Vo.shape[0]), "texels": int(mask.sum()),
                            "remesh_faces": int(Fr.shape[0]), **fmt}
        timings["_uv"] = uv_timings
    return out


def _reoffset(Vr, bvh, offset):
    cp, _, ok = bvh.closest_point(Vr)
    dv = Vr - cp
    dist = dv.norm(dim=1, keepdim=True)
    f = (offset / dist.clamp_min(1e-12)).clamp(max=1.0)
    return torch.where(ok[:, None] & (dist > 1e-9), cp + dv * f, Vr).contiguous()


def _preview(d, V, F, vol, lay, target, backend, path, tm):
    Vs, Fs = simplify(V, F, int(target), backend=backend, precluster=8)
    Vs, Fs = Vs.cuda().float(), Fs.cuda().long()
    tm("simplify")
    att = vol.trilinear((Vs - d["origin"]) / d["voxel_size"]).clamp(0, 1)
    col = torch.cat([_srgb_to_linear(att[:, lay["base_color"]]), torch.ones_like(att[:, :1])], 1)
    metal = float(att[:, lay["metallic"]].median())
    rough = float(att[:, lay["roughness"]].median())
    N = vertex_normals(Vs, Fs)
    tm("attr_sample")
    data = _glb.build_glb(_to_gltf_axes(Vs).cpu().numpy(), Fs.int().cpu().numpy(), normals=_to_gltf_axes(N).cpu().numpy(),
                          colors=col.cpu().numpy(), metallic_factor=metal, roughness_factor=rough)
    if path:
        with open(path, "wb") as fh:
            fh.write(data)
    tm("write")
    return path or data
