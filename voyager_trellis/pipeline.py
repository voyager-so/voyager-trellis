"""TrellisTurbo: the Python API (variations -> refine) on top of Microsoft's TRELLIS.2 pipeline code.

    from voyager_trellis import TrellisTurbo
    tt = TrellisTurbo.from_pretrained()                 # voyager-so/TRELLIS.2-Turbo, else microsoft/TRELLIS.2-4B + fast settings
    vs = tt.variations("chair.png", n=10)               # 10 previews (512 shape), batched, one seed per item
    vs.save("out/variations.pt"); vs.grid_image().save("out/grid.png")
    r = tt.refine(vs, index=3, path="out/chair.glb")    # continue variation #3 -> 1024 cascade -> texture -> fast GLB

Requires the `trellis2` package (github.com/microsoft/TRELLIS.2 and its CUDA extensions) to be importable.
"""
import dataclasses
import io
import logging
import os
import time

import torch

from . import export as X
from . import render as R
from . import weights as W

log = logging.getLogger("voyager_trellis")

# Turbo defaults: 4 steps per flow, guidance 1 (no unconditional pass). With the stock microsoft weights these are
# speed settings only (quality drops: docs/turbo/compat.md); the distilled weights are trained for them.
FAST = {"sparse_structure": {"steps": 4, "guidance_strength": 1.0},
        "shape": {"steps": 4, "guidance_strength": 1.0},
        "tex": {"steps": 12, "guidance_strength": 1.0}}  # v1: texture is the stock flow at its default
MAX_SS_VOXELS = 16000  # of 32^3 at 512: near-full (degenerate) structures OOM the shape decoder


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _Clock:
    def __init__(self):
        _sync()
        self.t = time.perf_counter()
        self.rec = {}

    def __call__(self, key):
        _sync()
        now = time.perf_counter()
        self.rec[key] = round(self.rec.get(key, 0.0) + now - self.t, 3)
        self.t = now


@dataclasses.dataclass
class Variation:
    index: int                 # position in the requested batch (the "#k" label)
    seed: int
    coords: torch.Tensor       # [N, 3] int32, 32^3 grid (512 shape latent coords)
    feats: torch.Tensor        # [N, C] float32, denormalised 512 shape latent
    preview: torch.Tensor = None   # [H, W, 3] float render
    glb: str = None


@dataclasses.dataclass
class VariationSet:
    image: object              # preprocessed PIL image (RGB, background removed, cropped)
    variations: list
    dropped: list
    seed: int
    n: int
    timings: dict
    settings: dict
    weights: str

    def __getitem__(self, index):
        for v in self.variations:
            if v.index == index:
                return v
        raise KeyError(f"variation #{index} not available (kept: {[v.index for v in self.variations]}, "
                       f"dropped: {self.dropped})")

    def grid_image(self, cols=5):
        import numpy as np
        from PIL import Image
        g = R.grid([v.preview for v in self.variations], [f"#{v.index}  seed {v.seed}" for v in self.variations], cols)
        return Image.fromarray((g.numpy() * 255).astype(np.uint8))

    def save(self, path):
        buf = io.BytesIO()
        self.image.save(buf, format="PNG")
        torch.save({"format": "voyager-trellis-variations/1", "image_png": buf.getvalue(), "seed": self.seed, "n": self.n,
                    "dropped": self.dropped, "timings": self.timings, "settings": self.settings, "weights": self.weights,
                    "variations": [{"index": v.index, "seed": v.seed, "coords": v.coords, "feats": v.feats,
                                    "glb": v.glb} for v in self.variations]}, path)
        return path

    @classmethod
    def load(cls, path):
        from PIL import Image
        d = torch.load(path, map_location="cpu", weights_only=False)
        img = Image.open(io.BytesIO(d["image_png"])).convert("RGB")
        vs = [Variation(v["index"], v["seed"], v["coords"], v["feats"], glb=v.get("glb")) for v in d["variations"]]
        return cls(img, vs, d["dropped"], d["seed"], d["n"], d["timings"], d["settings"], d["weights"])


def _voxel_colors(vertices, coords, attrs, res):
    """Nearest-voxel base colour at each vertex (Z-up, [-0.5, 0.5]) via sorted voxel keys; grey where missing."""
    c = coords.long()
    keys = (c[:, 0] * res + c[:, 1]) * res + c[:, 2]
    order = torch.argsort(keys)
    sk = keys[order]
    q = ((vertices + 0.5) * res).floor().long().clamp(0, res - 1)
    qk = (q[:, 0] * res + q[:, 1]) * res + q[:, 2]
    pos = torch.searchsorted(sk, qk).clamp(max=sk.numel() - 1)
    hit = sk[pos] == qk
    col = torch.full((vertices.shape[0], 3), 0.7, device=vertices.device)
    col[hit] = attrs[order[pos[hit]], :3].float().clamp(0, 1)
    return col


def seed_flexgemm_cache(repo, is_local, revision=None):
    """TRELLIS.2's decoders (FlexGEMM) autotune Triton kernels per (log2 size, channels) on first sight: ten fresh
    variations on a cold machine can spend minutes there (docs/turbo/packaging.md). If no cache exists yet, seed it
    from `VOYAGER_TRELLIS_AUTOTUNE` (a json path) or from `autotune/flex_gemm_<gpu>.json` in the weights repo.
    Must run before `trellis2` (and so `flex_gemm`) is imported. NOTE: measured on Modal, the JSON alone did not remove
    the cold cost (the Triton compile cache is needed too); kept as plumbing for a cache we ship with the weights."""
    import re
    import shutil
    dst = os.environ.get("FLEX_GEMM_AUTOTUNE_CACHE_PATH") or os.path.expanduser("~/.flex_gemm/autotune_cache.json")
    if os.path.exists(dst) or not torch.cuda.is_available():
        return None
    src = os.environ.get("VOYAGER_TRELLIS_AUTOTUNE")
    if not src:
        name = "autotune/flex_gemm_" + re.sub(r"[^a-z0-9]+", "_", torch.cuda.get_device_name().lower()).strip("_") + ".json"
        try:
            if is_local:
                src = os.path.join(repo, name) if os.path.exists(os.path.join(repo, name)) else None
            else:
                from huggingface_hub import hf_hub_download
                src = hf_hub_download(repo, name, revision=revision)
        except Exception:  # noqa: BLE001 - no cache for this GPU: autotune as usual
            src = None
    if src and os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        log.info("voyager_trellis: seeded FlexGEMM autotune cache from %s", src)
        return src
    return None


def _to_yup(v):
    return torch.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


class TrellisTurbo:
    def __init__(self, pipe, source, settings):
        self.pipe = pipe
        self.source = source
        self.settings = settings

    # ------------------------------------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, repo_id=None, *, fallback=W.FALLBACK_REPO, revision=None, device="cuda", low_vram=False,
                        dinov3=None, rembg=None, fast=None):
        """repo_id: HF repo id or local dir (default voyager-so/TRELLIS.2-Turbo, env VOYAGER_TRELLIS_REPO).
        fast: force (True) / skip (False) our 4-step guidance-1 settings; default: only on the fallback weights
        (the Turbo repo's pipeline.json already carries them)."""
        res = W.resolve(repo_id, fallback, revision)
        cfg_dir = W.patched_config_dir(res, dinov3=dinov3, rembg=rembg, low_vram=low_vram)
        autotune = seed_flexgemm_cache(res["base"] if res["is_local"] else res["repo"], res["is_local"], revision)
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        t0 = time.perf_counter()
        pipe = Trellis2ImageTo3DPipeline.from_pretrained(cfg_dir)
        pipe.low_vram = bool(low_vram)
        pipe.to(torch.device(device))
        use_fast = res["is_fallback"] if fast is None else bool(fast)
        settings = {k: dict(v) for k, v in FAST.items()} if use_fast else {"sparse_structure": {}, "shape": {}, "tex": {}}
        source = {"repo": res["repo"], "is_fallback": res["is_fallback"], "fast_settings": use_fast,
                  "load_s": round(time.perf_counter() - t0, 1), "export_backend": X.backend_name(),
                  "autotune_seed": autotune}
        log.info("voyager_trellis: loaded %s", source)
        return cls(pipe, source, settings)

    def _params(self, stage, steps=None, cfg=None):
        p = dict(self.settings.get(stage, {}))
        if steps:
            p["steps"] = int(steps)
        if cfg is not None:
            p["guidance_strength"] = float(cfg)
        return p

    def preprocess(self, image):
        from PIL import Image
        if isinstance(image, str):
            image = Image.open(image)
        return self.pipe.preprocess_image(image)

    def _move(self, name, dev):
        if self.pipe.low_vram:
            self.pipe.models[name].to(dev)

    # ------------------------------------------------------------------------------------------------ variations
    @torch.no_grad()
    def variations(self, image, n=10, seed=0, preview="shape", ss_steps=None, shape_steps=None, tex_steps=None,
                   cfg=None, glb_dir=None, preview_size=256, preprocessed=False):
        """N preview variations (sparse structure + 512 shape; preview='color' adds the 512 texture flow and vertex
        colours). Variation k uses seed + k; empty / degenerate structures are dropped, not fatal.
        glb_dir: also write a light preview GLB per variation (needs the fast export)."""
        from trellis2.modules.sparse import SparseTensor  # noqa: F401  (import check)
        p = self.pipe
        dev = p.device
        clk = _Clock()
        pre = image if preprocessed else self.preprocess(image)
        clk("preprocess")
        cond = p.get_cond([pre], 512)
        c = {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in cond.items()}
        clk("cond")
        seeds = [int(seed) + i for i in range(n)]
        flow = p.models["sparse_structure_flow_model"]
        reso, ch = flow.resolution, flow.in_channels
        noise = torch.stack([torch.randn(ch, reso, reso, reso, generator=torch.Generator().manual_seed(s))
                             for s in seeds]).to(dev)
        self._move("sparse_structure_flow_model", dev)
        z = p.sparse_structure_sampler.sample(flow, noise, **c, **{**p.sparse_structure_sampler_params,
                                                                     **self._params("sparse_structure", ss_steps, cfg)},
                                              verbose=False).samples
        self._move("sparse_structure_flow_model", "cpu")
        self._move("sparse_structure_decoder", dev)
        occ = p.models["sparse_structure_decoder"](z) > 0
        self._move("sparse_structure_decoder", "cpu")
        if occ.shape[2] != 32:
            r = occ.shape[2] // 32
            occ = torch.nn.functional.max_pool3d(occ.float(), r, r, 0) > 0.5
        counts = occ.flatten(1).sum(1).tolist()
        keep = [i for i, k in enumerate(counts) if 0 < k <= MAX_SS_VOXELS]
        dropped = [i for i in range(n) if i not in keep]
        clk("sparse_structure")
        if not keep:
            raise RuntimeError(f"all {n} sparse structures empty/degenerate (voxels: {counts})")
        coords = torch.argwhere(occ[keep])[:, [0, 2, 3, 4]].int()
        ck = {k: v[:len(keep)] for k, v in c.items()}
        torch.manual_seed(int(seed))
        slat = p.sample_shape_slat(ck, p.models["shape_slat_flow_model_512"], coords,
                                   {**self._params("shape", shape_steps, cfg)})
        clk("shape_flow")
        tex = None
        if preview == "color":
            tex = p.sample_tex_slat(ck, p.models["tex_slat_flow_model_512"], slat, self._params("tex", tex_steps, cfg))
            clk("tex_flow")
        out = []
        for j, i in enumerate(keep):
            s_j = slat[j]
            try:  # a degenerate structure can prune to nothing inside the decoder (empty sparse tensor) or OOM
                meshes, subs = p.decode_shape_slat(s_j, 512)
                m = meshes[0]
                if m.vertices.shape[0] == 0:
                    raise IndexError("empty mesh")
                col = None
                if tex is not None:
                    vox = p.decode_tex_slat(tex[j], subs)
                    col = _voxel_colors(m.vertices.float(), vox.coords[:, 1:], vox.feats, 512)
            except (IndexError, RuntimeError) as e:  # torch.OutOfMemoryError is a RuntimeError
                log.warning("variation #%d dropped at decode: %s", i, str(e).splitlines()[0][:160])
                dropped.append(i)
                torch.cuda.empty_cache()
                clk("decode")
                continue
            clk("decode")
            V = _to_yup(m.vertices.float())
            prev = R.render_mesh(V, m.faces, col, size=preview_size, device=dev)
            clk("render")
            var = Variation(i, seeds[i], s_j.coords[:, 1:].int().cpu(), s_j.feats.float().cpu(), prev)
            if glb_dir:
                os.makedirs(glb_dir, exist_ok=True)
                path = os.path.join(glb_dir, f"variation_{i:02d}.glb")
                if tex is not None:
                    d = {"vertices": m.vertices, "faces": m.faces, "coords": vox.coords[:, 1:], "attrs": vox.feats,
                         "voxel_size": 1 / 512, "origin": [-0.5, -0.5, -0.5], "voxel_shape": [512, 512, 512]}
                else:
                    d = X.shape_only_decoded(m.vertices, m.faces)
                X.export_glb(d, path, mode="preview", target_tris=20000)
                var.glb = path
                clk("preview_glb")
            out.append(var)
            del meshes, subs
        torch.cuda.empty_cache()
        if not out:
            raise RuntimeError(f"all {n} variations failed (voxels: {counts})")
        clk.rec["total"] = round(sum(v for k, v in clk.rec.items()), 3)
        return VariationSet(pre, out, sorted(dropped), int(seed), n, clk.rec, {"preview": preview, **self.settings},
                            self.source["repo"])

    # ------------------------------------------------------------------------------------------------ refine
    @torch.no_grad()
    def refine(self, source, index=None, path="refined.glb", resolution=1024, hr_steps=None, tex_steps=None,
               cfg=None, target_tris=700000, tex_size=2048, export_backend="auto", seed=None):
        """source: a VariationSet (or a path to one saved with .save()) plus `index`, or an image plus `seed`
        (re-creates that seed's variation first). Continues the variation's own 512 shape latent, so the GLB
        matches the preview. -> dict(path, timings, ...)."""
        from trellis2.modules.sparse import SparseTensor
        p = self.pipe
        dev = p.device
        if isinstance(source, str) and source.endswith(".pt"):
            source = VariationSet.load(source)
        if not isinstance(source, VariationSet):
            seed = 0 if seed is None else int(seed)
            source = self.variations(source, n=1, seed=seed)
            index = 0
        var = source[index if index is not None else source.variations[0].index]
        clk = _Clock()
        pre = source.image
        coords = torch.cat([torch.zeros(var.coords.shape[0], 1, dtype=torch.int32), var.coords], 1).to(dev)
        lr = SparseTensor(feats=var.feats.to(dev), coords=coords)
        if int(resolution) == 512:
            cond = p.get_cond([pre], 512)
            shape_slat, res, tex_flow = lr, 512, p.models["tex_slat_flow_model_512"]
            clk("cond")
        else:
            cond = p.get_cond([pre], 1024)
            clk("cond")
            self._move("shape_slat_decoder", dev)
            hr = p.models["shape_slat_decoder"].upsample(lr, upsample_times=4)
            self._move("shape_slat_decoder", "cpu")
            hr_res = 1024
            q = torch.cat([hr[:, :1], ((hr[:, 1:] + 0.5) / 512 * (hr_res // 16)).int()], 1).unique(dim=0)
            flow = p.models["shape_slat_flow_model_1024"]
            torch.manual_seed(var.seed)
            noise = SparseTensor(feats=torch.randn(q.shape[0], flow.in_channels).to(dev), coords=q)
            self._move("shape_slat_flow_model_1024", dev)
            s = p.shape_slat_sampler.sample(flow, noise, **cond, **{**p.shape_slat_sampler_params,
                                                                     **self._params("shape", hr_steps, cfg)},
                                            verbose=False).samples
            self._move("shape_slat_flow_model_1024", "cpu")
            nrm = p.shape_slat_normalization
            shape_slat = s * torch.tensor(nrm["std"])[None].to(dev) + torch.tensor(nrm["mean"])[None].to(dev)
            res, tex_flow = hr_res, p.models["tex_slat_flow_model_1024"]
            clk("shape_1024")
        torch.manual_seed(var.seed + 1)
        tex_slat = p.sample_tex_slat(cond, tex_flow, shape_slat, self._params("tex", tex_steps, cfg))
        clk("tex_flow")
        mesh = p.decode_latent(shape_slat, tex_slat, res)[0]
        clk("decode")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        r = X.export_glb(mesh, path, mode="full", target_tris=target_tris, tex_size=tex_size, backend=export_backend)
        clk("export")
        del mesh
        torch.cuda.empty_cache()
        clk.rec["total"] = round(sum(clk.rec.values()), 3)
        return {"path": path, "index": var.index, "seed": var.seed, "resolution": res, "export_backend": r["backend"],
                "timings": clk.rec, "weights": self.source["repo"]}
