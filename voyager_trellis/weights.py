"""Resolve TRELLIS.2 weights from a Hugging Face repo id (or local dir) and build a patched pipeline.json.

Default repo: voyager-so/TRELLIS.2-Turbo (our distilled weights, original pipeline.json layout). Until it exists (or if
it is unreachable) we fall back to microsoft/TRELLIS.2-4B and apply our fast sampler settings on top.

Patches (written to a small local config dir; the HF cache is never modified):
  - model entries become absolute (`<repo>/<ckpt>` or `<local dir>/<ckpt>`), so the config can live anywhere;
  - background removal: a fixed BiRefNet snapshot (MIT, ungated), unless overridden;
  - DINOv3: kept as the official gated `facebook/dinov3-vitl16-pretrain-lvd1689m` unless `dinov3=` /
    VOYAGER_TRELLIS_DINOV3 points elsewhere (you must accept Meta's DINOv3 licence on its HF page to download it).
"""
import hashlib
import json
import logging
import os

DEFAULT_REPO = "voyager-so/TRELLIS.2-Turbo"
FALLBACK_REPO = "microsoft/TRELLIS.2-4B"
DEFAULT_REMBG = "ZhengPeng7/BiRefNet"
DEFAULT_REMBG_REVISION = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"
log = logging.getLogger("voyager_trellis")


def _cache_dir():
    root = os.environ.get("VOYAGER_TRELLIS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "voyager_trellis")
    os.makedirs(root, exist_ok=True)
    return root


def fetch_config(repo, revision=None):
    """-> (pipeline.json dict, base path for its relative model entries, is_local). Raises on failure."""
    if os.path.isdir(repo):
        with open(os.path.join(repo, "pipeline.json")) as fh:
            return json.load(fh), os.path.abspath(repo), True
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, "pipeline.json", revision=revision)
    with open(p) as fh:
        return json.load(fh), repo, False


def resolve(repo=None, fallback=FALLBACK_REPO, revision=None):
    """-> dict(repo, config, base, is_local, is_fallback). Tries `repo` (default voyager-so/TRELLIS.2-Turbo), then
    `fallback` (stock weights; callers then apply the fast settings)."""
    repo = repo or os.environ.get("VOYAGER_TRELLIS_REPO") or DEFAULT_REPO
    tried = []
    for r, is_fb in ((repo, False), (fallback, True)):
        if not r or r in [t[0] for t in tried]:
            continue
        try:
            cfg, base, local = fetch_config(r, revision if not is_fb else None)
            if tried:
                log.warning("voyager_trellis: %s unavailable (%s); using %s with fast settings", tried[0][0],
                            tried[0][1], r)
            return {"repo": r, "config": cfg, "base": base, "is_local": local, "is_fallback": is_fb and r != repo}
        except Exception as e:  # noqa: BLE001 - RepositoryNotFound / gated / offline: try the fallback
            tried.append((r, f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"))
    raise RuntimeError(f"could not load TRELLIS.2 weights from any of: {tried}")


def patched_config_dir(res, dinov3=None, rembg=None, low_vram=None):
    """Write the patched pipeline.json to <cache>/<hash>/pipeline.json and return that directory."""
    cfg = json.loads(json.dumps(res["config"]))
    a = cfg["args"]
    base = res["base"]
    for k, v in a["models"].items():
        if res["is_local"] and os.path.exists(os.path.join(base, v + ".json")):
            a["models"][k] = os.path.join(base, v)
        elif not res["is_local"] and v.startswith("ckpts/"):
            a["models"][k] = f"{base}/{v}"
    dinov3 = dinov3 or os.environ.get("VOYAGER_TRELLIS_DINOV3")
    if dinov3:
        a["image_cond_model"]["args"]["model_name"] = dinov3
    rembg = rembg or os.environ.get("VOYAGER_TRELLIS_REMBG") or DEFAULT_REMBG
    if rembg == DEFAULT_REMBG:
        from huggingface_hub import snapshot_download

        # TRELLIS.2's BiRefNet loader accepts a local path but has no revision argument.
        rembg = snapshot_download(DEFAULT_REMBG, revision=DEFAULT_REMBG_REVISION,
                                  allow_patterns=["config.json", "*.py", "model.safetensors"])
    a["rembg_model"] = {"name": "BiRefNet", "args": {"model_name": rembg}}
    if low_vram is not None:
        a["low_vram"] = bool(low_vram)
    blob = json.dumps(cfg, sort_keys=True)
    d = os.path.join(_cache_dir(), "configs", hashlib.sha1(blob.encode()).hexdigest()[:16])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "pipeline.json"), "w") as fh:
        fh.write(blob)
    return d
