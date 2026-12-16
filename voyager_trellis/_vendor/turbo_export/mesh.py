"""Mesh steps of the export: hole fill, narrow-band dual-contouring remesh, simplification, UV unwrap, normals.

Backends (all permissive):
- CuMesh (MIT, github.com/JeffreyXiang/CuMesh; already a TRELLIS.2 dependency): GPU hole fill, QEM simplify, chart
  clustering + its vendored xatlas (MIT) packing, sparse dual contouring. CuMesh also vendors cuBVH (NVIDIA
  non-commercial) in a *separate* extension (`cumesh._cubvh`). We never call it, and when cumesh is not imported yet we
  load the package without running its __init__ (which imports bvh.py) so the non-commercial binary is not even loaded.
- meshoptimizer (MIT) + xatlas (MIT) on the CPU: the fallback when CuMesh is not installed.
"""
import importlib.util
import math
import sys
import types

import numpy as np
import torch


# ------------------------------------------------------------------------------------------------ cumesh loading
def load_cumesh():
    """-> (CuMesh class, _C extension) or (None, None). Never imports cumesh.bvh / cumesh._cubvh ourselves."""
    try:
        if "cumesh" in sys.modules and hasattr(sys.modules["cumesh"], "CuMesh"):
            import cumesh
            from cumesh import _C
            return cumesh.CuMesh, _C
        spec = importlib.util.find_spec("cumesh")
        if spec is None or not spec.submodule_search_locations:
            return None, None
        if "cumesh" not in sys.modules:
            pkg = types.ModuleType("cumesh")
            pkg.__path__ = list(spec.submodule_search_locations)
            pkg.__spec__ = spec
            sys.modules["cumesh"] = pkg  # stub package: submodules import, __init__ (-> bvh -> _cubvh) does not run
        from cumesh.cumesh import CuMesh
        from cumesh import _C
        return CuMesh, _C
    except Exception:  # noqa: BLE001
        return None, None


def has_cumesh():
    return load_cumesh()[0] is not None


# ------------------------------------------------------------------------------------------------ basic ops
def fill_holes(V, F, max_perimeter=3e-2):
    CuMesh, _ = load_cumesh()
    if CuMesh is None:
        return V, F
    m = CuMesh()
    m.init(V.float().cuda().contiguous(), F.int().cuda().contiguous())
    m.fill_holes(max_hole_perimeter=max_perimeter)
    return m.read()


def vertex_normals(V, F):
    """Area-weighted vertex normals (torch, any device)."""
    F = F.long()
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    n = torch.zeros_like(V)
    for k in range(3):
        n.index_add_(0, F[:, k], fn)
    ln = n.norm(dim=1, keepdim=True)
    bad = (ln < 1e-20).squeeze(1)
    if bad.any():  # cancelling / degenerate neighbourhoods: any adjacent non-degenerate face normal, else +Z
        fu = torch.nn.functional.normalize(fn, dim=1, eps=1e-30)
        ok = fn.norm(dim=1) > 0
        alt = torch.zeros_like(V)
        alt[:, 2] = 1.0
        for k in range(3):
            alt[F[ok, k]] = fu[ok]
        n = torch.where(bad[:, None], alt, n)
        ln = n.norm(dim=1, keepdim=True)
    return n / ln.clamp_min(1e-30)


# ------------------------------------------------------------------------------------------------ remesh
_EDGE_NB = [[[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]]
_OFFS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]


def _hashmap(res, capacity, dev):
    vol = res ** 3
    dt = torch.uint32 if vol < 2 ** 32 else torch.uint64
    return (torch.full((capacity,), torch.iinfo(dt).max, dtype=dt, device=dev),
            torch.empty((capacity,), dtype=torch.uint32, device=dev))


def remesh_dc(V, F, bvh, resolution, center=None, scale=1.0, band=1.0):
    """Narrow-band UDF dual contouring. A port of CuMesh's remesh_narrow_band_dc (MIT, (c) 2025 Jianfeng Xiang) that
    takes any `bvh` with cuBVH's unsigned_distance() signature (we pass turbo.export.project.WarpBVH)."""
    _, _C = load_cumesh()
    assert _C is not None, "remesh needs CuMesh's _C extension"
    dev = V.device
    center = torch.zeros(3, device=dev) if center is None else center
    scale = (resolution + 3 * band) / resolution * scale
    offs = torch.tensor(_OFFS, dtype=torch.int32, device=dev)
    eps = band * scale / resolution
    base = resolution
    while base > 32:
        base //= 2
    r = torch.arange(base, device=dev)
    coords = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).int().reshape(-1, 3)
    while True:
        cell = scale / base
        pts = ((coords.float() + 0.5) / base - 0.5) * scale + center
        d = (bvh.unsigned_distance(pts)[0] - eps).abs()
        coords = coords[d < 0.87 * cell]
        if base >= resolution:
            break
        base *= 2
        coords = (coords * 2).unsqueeze(1) + offs.unsqueeze(0)
        coords = coords.reshape(-1, 3)
    nvox = coords.shape[0]
    hv = _hashmap(resolution, 2 * nvox, dev)
    z = torch.zeros_like(coords[:, :1])
    _C.hashmap_insert_3d_idx_as_val_cuda(*hv, torch.cat([z, coords], 1), resolution, resolution, resolution)
    coords = coords.contiguous()
    gv = _C.get_sparse_voxel_grid_active_vertices(*hv, coords, resolution, resolution, resolution)
    dv = bvh.unsigned_distance((gv.float() / resolution - 0.5) * scale + center)[0] - eps
    hg = _hashmap(resolution + 1, 2 * gv.shape[0], dev)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hg, torch.cat([torch.zeros_like(gv[:, :1]), gv], 1),
                                         resolution + 1, resolution + 1, resolution + 1)
    dual, inter = _C.simple_dual_contour(*hg, coords, dv, resolution + 1, resolution + 1, resolution + 1)
    nb = torch.tensor(_EDGE_NB, dtype=torch.int32, device=dev).unsqueeze(0)
    conn = (coords.reshape(nvox, 1, 1, 3) + nb)[inter != 0]
    inter = inter[inter != 0]
    M = conn.shape[0]
    key = torch.cat([torch.zeros((M * 4, 1), dtype=torch.int, device=dev), conn.reshape(-1, 3)], 1)
    qi = _C.hashmap_lookup_3d_cuda(*hv, key, resolution, resolution, resolution).reshape(M, 4).int()
    ok = (qi != -1).all(1) if qi.dtype == torch.int32 else (qi != 0xffffffff).all(1)
    qi, idir = qi[ok], inter[ok].int()
    uv = torch.unique(qi.reshape(-1))
    dual = dual[uv]
    vmap = torch.zeros((nvox,), dtype=torch.int32, device=dev)
    vmap[uv] = torch.arange(uv.shape[0], dtype=torch.int32, device=dev)
    qi = vmap[qi.long()].long()
    mv = (dual / resolution - 0.5) * scale + center
    s1p, s1n = torch.tensor([0, 2, 1, 0, 3, 2], device=dev), torch.tensor([0, 1, 2, 0, 2, 3], device=dev)
    s2p, s2n = torch.tensor([0, 3, 1, 3, 2, 1], device=dev), torch.tensor([0, 1, 3, 3, 1, 2], device=dev)

    def split(sp, sn):
        t = torch.where((idir == 1).unsqueeze(1), qi[:, sp], qi[:, sn])
        n0 = torch.cross(mv[t[:, 1]] - mv[t[:, 0]], mv[t[:, 2]] - mv[t[:, 0]], dim=1)
        n1 = torch.cross(mv[t[:, 2]] - mv[t[:, 1]], mv[t[:, 3]] - mv[t[:, 1]], dim=1)
        return t, (n0 * n1).sum(1).abs()
    t0, a0 = split(s1p, s1n)
    t1, a1 = split(s2p, s2n)
    tris = torch.where((a0 > a1).unsqueeze(1), t0, t1).reshape(-1, 3)
    return mv.contiguous(), tris.int().contiguous()


def _keys(c, R):
    return (c[:, 0] * R + c[:, 1]) * R + c[:, 2]


def remesh_dc_torch(V, F, bvh, resolution, center=None, scale=1.0, band=1.0):
    """Same narrow-band UDF dual contouring as remesh_dc, in pure torch (+ the Warp BVH): no CuMesh needed.
    Hashmaps are replaced by sorted int64 keys + searchsorted / unique; the dual vertex is the mean of the voxel's edge
    crossings and quads are emitted across each voxel's max-corner edges, exactly as CuMesh's simple_dual_contour."""
    dev = V.device
    center = torch.zeros(3, device=dev) if center is None else center
    scale = (resolution + 3 * band) / resolution * scale
    offs = torch.tensor(_OFFS, dtype=torch.long, device=dev)
    eps = band * scale / resolution
    base = resolution
    while base > 32:
        base //= 2
    r = torch.arange(base, device=dev)
    coords = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    while True:
        pts = ((coords.float() + 0.5) / base - 0.5) * scale + center
        d = (bvh.unsigned_distance(pts)[0] - eps).abs()
        coords = coords[d < 0.87 * scale / base]
        if base >= resolution:
            break
        base *= 2
        coords = ((coords * 2).unsqueeze(1) + offs.unsqueeze(0)).reshape(-1, 3)
    R1 = resolution + 1
    nvox = coords.shape[0]
    corners = coords.unsqueeze(1) + offs.unsqueeze(0)                       # (N, 8, 3), corner i = OFFS[i]
    uk, inv = torch.unique(_keys(corners.reshape(-1, 3), R1), return_inverse=True)
    gv = torch.stack([uk // (R1 * R1), (uk // R1) % R1, uk % R1], 1)
    dv = bvh.unsigned_distance((gv.float() / resolution - 0.5) * scale + center)[0] - eps
    val = dv[inv].view(nvox, 8)
    # 12 edges as (corner a, corner b, axis); corner index = x + 2y + 4z
    E = torch.tensor([[0, 1, 0], [2, 3, 0], [4, 5, 0], [6, 7, 0], [0, 2, 1], [1, 3, 1], [4, 6, 1], [5, 7, 1],
                      [0, 4, 2], [1, 5, 2], [2, 6, 2], [3, 7, 2]], device=dev)
    va, vb = val[:, E[:, 0]], val[:, E[:, 1]]                               # (N, 12)
    cross = (va < 0) != (vb < 0)
    t = (-va / torch.where(cross, vb - va, torch.ones_like(va))).clamp(0, 1)
    pa = offs[E[:, 0]].float()                                              # (12, 3)
    ax = torch.nn.functional.one_hot(E[:, 2], 3).float()                    # (12, 3)
    pts = coords.float().unsqueeze(1) + pa.unsqueeze(0) + t.unsqueeze(-1) * ax.unsqueeze(0)
    cnt = cross.sum(1, keepdim=True)
    dual = torch.where(cnt > 0, (pts * cross.unsqueeze(-1)).sum(1) / cnt.clamp_min(1), coords.float() + 0.5)
    # max-corner edge flags (CuMesh: +1 if val1 < 0 <= val2, -1 if val1 >= 0 > val2)
    me = torch.tensor([[6, 7], [5, 7], [3, 7]], device=dev)
    v1, v2 = val[:, me[:, 0]], val[:, me[:, 1]]
    inter = torch.where((v1 < 0) & (v2 >= 0), 1, torch.where((v1 >= 0) & (v2 < 0), -1, 0)).int()
    nb = torch.tensor(_EDGE_NB, dtype=torch.long, device=dev)               # (3, 4, 3)
    sel = inter != 0
    conn = (coords.view(nvox, 1, 1, 3) + nb.unsqueeze(0))[sel]              # (M, 4, 3)
    idir = inter[sel]
    vk, order = torch.sort(_keys(coords, resolution))
    q = conn.reshape(-1, 3)
    inb = ((q >= 0) & (q < resolution)).all(1)
    k = _keys(q.clamp(0, resolution - 1), resolution)
    pos = torch.searchsorted(vk, k).clamp_max(nvox - 1)
    hit = inb & (vk[pos] == k)
    qi = torch.where(hit, order[pos], torch.full_like(pos, -1)).view(-1, 4)
    ok = (qi >= 0).all(1)
    qi, idir = qi[ok], idir[ok]
    used = torch.unique(qi.reshape(-1))
    vmap = torch.zeros(nvox, dtype=torch.long, device=dev)
    vmap[used] = torch.arange(used.shape[0], device=dev)
    qi = vmap[qi]
    mv = (dual[used] / resolution - 0.5) * scale + center
    s1p, s1n = torch.tensor([0, 2, 1, 0, 3, 2], device=dev), torch.tensor([0, 1, 2, 0, 2, 3], device=dev)
    s2p, s2n = torch.tensor([0, 3, 1, 3, 2, 1], device=dev), torch.tensor([0, 1, 3, 3, 1, 2], device=dev)

    def split(sp, sn):
        tt = torch.where((idir == 1).unsqueeze(1), qi[:, sp], qi[:, sn])
        n0 = torch.cross(mv[tt[:, 1]] - mv[tt[:, 0]], mv[tt[:, 2]] - mv[tt[:, 0]], dim=1)
        n1 = torch.cross(mv[tt[:, 2]] - mv[tt[:, 1]], mv[tt[:, 3]] - mv[tt[:, 1]], dim=1)
        return tt, (n0 * n1).sum(1).abs()
    t0, a0 = split(s1p, s1n)
    t1, a1 = split(s2p, s2n)
    tris = torch.where((a0 > a1).unsqueeze(1), t0, t1).reshape(-1, 3)
    return mv.float().contiguous(), tris.int().contiguous()


# ------------------------------------------------------------------------------------------------ simplify
def simplify(V, F, target, backend="auto", cumesh_opts=None, precluster=None):
    """-> (V, F) with <= target faces (cumesh) or ~target (meshopt).
    precluster: if set and the mesh has more than precluster * target faces, a GPU vertex-clustering pass first
    reduces it to ~precluster * target (bounds QEM time: CuMesh's simplifier occasionally takes 5-10x longer)."""
    if F.shape[0] <= target:
        return V, F
    if precluster and V.is_cuda and F.shape[0] > precluster * target:
        V, F = cluster_decimate(V, F, int(precluster * target))
    if backend == "auto":
        backend = "cumesh" if has_cumesh() and V.is_cuda else "meshopt"
    if backend == "cumesh":
        CuMesh, _ = load_cumesh()
        m = CuMesh()
        m.init(V.float().contiguous(), F.int().contiguous())
        m.simplify(int(target), options=cumesh_opts or {})
        return m.read()
    import meshoptimizer as mo
    dev = V.device
    if V.is_cuda and F.shape[0] > 8 * target:
        V, F = cluster_decimate(V, F, 8 * int(target))  # GPU vertex clustering first: meshopt is single-threaded
    idx = np.ascontiguousarray(F.cpu().numpy().reshape(-1), np.uint32)
    pos = np.ascontiguousarray(V.cpu().numpy(), np.float32)
    dst = np.zeros_like(idx)
    err = np.zeros(1, np.float32)
    n = mo.simplify(dst, idx, pos, target_index_count=3 * int(target), target_error=1.0, options=0, result_error=err)
    if n > 3.9 * target:  # topology-locked: allow pruning of small components
        dst2 = np.zeros_like(idx)
        n2 = mo.simplify(dst2, idx, pos, target_index_count=3 * int(target), target_error=1.0,
                         options=mo.SIMPLIFY_PRUNE, result_error=err)
        if n2 > 0:  # PRUNE at target_error=1.0 can delete every component (empty GLB on 2/10 Pixal3D outputs)
            dst, n = dst2, n2
    F2 = dst[:n].reshape(-1, 3)
    used, inv = np.unique(F2, return_inverse=True)
    return (torch.from_numpy(pos[used]).to(dev), torch.from_numpy(inv.reshape(-1, 3).astype(np.int32)).to(dev))


def cluster_decimate(V, F, target_faces):
    """Fast GPU vertex clustering on a uniform grid sized so ~target_faces survive (each cell -> mean position).
    Used only as a pre-pass before QEM (meshoptimizer) when CuMesh is unavailable."""
    F = F.long()
    lo, hi = V.min(0).values, V.max(0).values
    ext = float((hi - lo).max().clamp_min(1e-9))
    area = 0.5 * torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1).norm(dim=1).sum() / ext ** 2
    # a surface of area A (unit box) at grid res g has ~A*g^2 occupied cells -> ~2*A*g^2 faces
    g = int(max(16, min(4096, math.sqrt(target_faces / (2 * float(area) + 1e-9)))))
    c = ((V - lo) / ext * (g - 1e-3)).long()
    key = (c[:, 0] * g + c[:, 1]) * g + c[:, 2]
    uk, cell = torch.unique(key, return_inverse=True)
    n = uk.shape[0]
    Vn = torch.zeros(n, 3, device=V.device).index_add_(0, cell, V.float())
    Vn /= torch.zeros(n, device=V.device).index_add_(0, cell, torch.ones_like(V[:, 0])).unsqueeze(1)
    Fn = cell[F]
    good = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])
    Fn = Fn[good]
    srt = torch.sort(Fn, 1).values
    k = (srt[:, 0] * n + srt[:, 1]) * n + srt[:, 2] if n < 2 ** 21 else srt[:, 0] * (n * n) + srt[:, 1] * n + srt[:, 2]
    _, first = np.unique(k.cpu().numpy(), return_index=True)
    Fn = Fn[torch.from_numpy(np.sort(first)).to(V.device)]
    return Vn, Fn.int()


def box_charts(V, F, nbins=6):
    """GPU charting for the no-CuMesh UV path: faces binned by dominant normal axis (+-x, +-y, +-z), split into
    vertices duplicated per bin so xatlas sees each bin's connected pieces as separate UV charts; planar projection onto its axis plane (all its normals are
    within ~55 deg of the axis, so no flips). -> (Vc (N,3), Fc (M,3), UVc (N,2) world units, vmap (N,) into V)."""
    F = F.long()
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    a = fn.abs().argmax(1)
    sgn = (fn.gather(1, a[:, None]).squeeze(1) < 0).long()
    fbin = a * 2 + sgn
    # chart vertices: (vertex, bin) pairs
    vb = F * 8 + fbin[:, None]                                               # (M, 3)
    uk, inv = torch.unique(vb.reshape(-1), return_inverse=True)
    Fc = inv.view(-1, 3)
    vmap = uk // 8
    vbin = uk % 8
    ax = vbin // 2
    P = V[vmap]
    i0 = torch.where(ax == 0, 1, 0)
    i1 = torch.where(ax == 2, 1, 2)
    u = P.gather(1, i0[:, None]).squeeze(1)
    v = P.gather(1, i1[:, None]).squeeze(1)
    u = torch.where(vbin % 2 == 1, -u, u)                                    # keep winding consistent for -axis bins
    return P, Fc, torch.stack([u, v], 1), vmap


# ------------------------------------------------------------------------------------------------ uv
def uv_unwrap(V, F, backend="auto", tex_size=2048, pack_opts=None, chart_opts=None, timings=None):
    """-> (V_out (N, 3), F_out (M, 3) int, UV (N, 2) in [0, 1] (v = image row / H), vmap (N,), (Vb, Fb)) where vmap
    indexes the base mesh (Vb, Fb) that was unwrapped (CuMesh drops degenerate faces first; compute normals on it).

    cumesh backend: a port of CuMesh.uv_unwrap (MIT, (c) 2025 Jianfeng Xiang): GPU chart clustering, then CuMesh's
    vendored xatlas (MIT) parameterises + packs each cluster. Ported so the packing options are exposed and the phases
    can be timed. Default packing = xatlas defaults, like stock (packing at the exact texture resolution fills ~4% more
    texels but doubles pack time, see docs/turbo/export.md).
    pack_opts / chart_opts override the xatlas PackOptions / ChartOptions; timings receives per-phase seconds."""
    import time as _t
    if backend == "auto":
        backend = "cumesh" if has_cumesh() and V.is_cuda else "xatlas"
    dev = V.device
    tk = _t.perf_counter()

    def tick(k):
        nonlocal tk
        if timings is not None:
            torch.cuda.synchronize()
            now = _t.perf_counter()
            timings[k] = timings.get(k, 0.0) + now - tk
            tk = now
    if backend == "cumesh":
        CuMesh, _ = load_cumesh()
        from cumesh.xatlas import Atlas
        m = CuMesh()
        m.init(V.float().contiguous(), F.int().contiguous())
        m.remove_degenerate_faces()
        m.compute_charts(threshold_cone_half_angle_rad=math.radians(90.0), refine_iterations=0, global_iterations=1,
                         smooth_strength=1)
        nv, nf = m.read()
        nch, _cid, cvmap, cfaces, cvoff, cfoff = m.read_atlas_charts()
        cverts = nv[cvmap].cpu()
        cfaces, cvoff, cfoff, cvmap = cfaces.cpu(), cvoff.cpu().tolist(), cfoff.cpu().tolist(), cvmap.cpu()
        tick("uv_cluster_gpu")
        at = Atlas()
        vmaps = []
        for i in range(nch):
            at.add_mesh(cverts[cvoff[i]:cvoff[i + 1]], cfaces[cfoff[i]:cfoff[i + 1]] - cvoff[i])
            vmaps.append(cvmap[cvoff[i]:cvoff[i + 1]])
        tick("uv_add_meshes")
        at.compute_charts(**(chart_opts or {}))
        tick("uv_xatlas_charts")
        po = dict(pack_opts or {})
        at.pack_charts(**po)
        tick("uv_xatlas_pack")
        vm, fs, uvs, cnt = [], [], [], 0
        for i in range(nch):
            vmap_i, f_i, uv_i = at.get_mesh(i)
            vm.append(vmaps[i][vmap_i])
            fs.append(f_i + cnt)
            uvs.append(uv_i)
            cnt += vmap_i.shape[0]
        vm = torch.cat(vm).to(dev)
        out = (nv[vm].to(dev), torch.cat(fs).to(dev), torch.cat(uvs).to(dev), vm, (nv.to(dev), nf.to(dev)))
        tick("uv_gather")
        return out
    import xatlas
    if V.is_cuda and not (chart_opts or {}).get("full_xatlas"):
        # fast path: GPU box charts as input UVs, so xatlas only splits them into islands and packs
        Pc, Fc, UVc, vmap_c = box_charts(V.float(), F)
        tick("uv_box_charts")
        atlas = xatlas.Atlas()
        atlas.add_mesh(np.ascontiguousarray(Pc.cpu().numpy(), np.float32), np.ascontiguousarray(Fc.cpu().numpy(), np.uint32),
                       uvs=np.ascontiguousarray(UVc.cpu().numpy(), np.float32))
        co = xatlas.ChartOptions()
        co.use_input_mesh_uvs = True
        po = xatlas.PackOptions()
        po.bilinear = True; po.rotate_charts = True
        for k_, v_ in (pack_opts or {}).items():
            setattr(po, k_, v_)
        atlas.generate(co, po)
        tick("uv_xatlas_pack")
        vm, idx, uv = atlas[0]
        vm = torch.from_numpy(np.asarray(vm, np.int64)).to(dev)
        vmap = vmap_c[vm]
        return (V[vmap], torch.from_numpy(np.asarray(idx, np.int32)).to(dev), torch.from_numpy(np.asarray(uv, np.float32)).to(dev),
                vmap, (V, F))
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.ascontiguousarray(V.cpu().numpy(), np.float32), np.ascontiguousarray(F.cpu().numpy(), np.uint32))
    co = xatlas.ChartOptions()
    co.max_iterations = 1
    po = xatlas.PackOptions()
    po.resolution = int(tex_size); po.padding = 2; po.bilinear = True; po.rotate_charts = True
    atlas.generate(co, po)
    vmap, idx, uv = atlas[0]
    vmap = torch.from_numpy(np.asarray(vmap, np.int64)).to(dev)
    return (V[vmap], torch.from_numpy(np.asarray(idx, np.int32)).to(dev), torch.from_numpy(np.asarray(uv, np.float32)).to(dev),
            vmap, (V, F))
