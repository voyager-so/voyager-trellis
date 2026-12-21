"""voyager-trellis CLI.

    voyager-trellis generate chair.png --variations 10 --preview --out out/chair     # previews: grid.png + variations.pt
    voyager-trellis refine --from out/chair/variations.pt --pick 3 --out out/chair/chair_3.glb
    voyager-trellis generate chair.png --out out/chair                               # one full textured GLB (seed 0)
    voyager-trellis refine chair.png --seed 3 --out chair.glb                        # re-create seed 3, then refine
    voyager-trellis info                                                             # which weights / export backend

Every command prints one JSON object on stdout (paths, timings); logs go to stderr.
"""
import argparse
import json
import logging
import os
import sys


def _common(ap):
    g = ap.add_argument_group("weights")
    g.add_argument("--repo", default=None, help="HF repo id or local dir (default voyager-so/TRELLIS.2-Turbo; "
                                                "falls back to microsoft/TRELLIS.2-4B + fast settings)")
    g.add_argument("--dinov3", default=None, help="DINOv3 repo override (default: the official gated repo)")
    g.add_argument("--low-vram", action="store_true", help="stage-by-stage offload (~3 GB peak, slower)")
    g.add_argument("--fast", choices=["auto", "on", "off"], default="auto",
                   help="4-step / guidance-1 settings: auto = only on the fallback weights")
    ap.add_argument("--cfg", type=float, default=None, help="guidance strength override (1 = no uncond pass)")


def _load(a):
    from .pipeline import TrellisTurbo
    fast = {"auto": None, "on": True, "off": False}[a.fast]
    return TrellisTurbo.from_pretrained(a.repo, low_vram=a.low_vram, dinov3=a.dinov3, fast=fast)


def cmd_generate(a):
    tt = _load(a)
    os.makedirs(a.out, exist_ok=True)
    if a.preview:
        vs = tt.variations(a.image, n=a.variations, seed=a.seed, preview="color" if a.color else "shape",
                           ss_steps=a.ss_steps, shape_steps=a.shape_steps, cfg=a.cfg,
                           glb_dir=os.path.join(a.out, "glb") if a.glb else None)
        grid = os.path.join(a.out, "grid.png")
        vs.grid_image().save(grid)
        for v in vs.variations:
            from PIL import Image
            import numpy as np
            Image.fromarray((v.preview.numpy() * 255).astype(np.uint8)).save(os.path.join(a.out, f"variation_{v.index:02d}.png"))
        state = vs.save(os.path.join(a.out, "variations.pt"))
        return {"command": "generate", "mode": "preview", "grid": grid, "state": state,
                "variations": [{"index": v.index, "seed": v.seed, "voxels": int(v.coords.shape[0]), "glb": v.glb}
                               for v in vs.variations],
                "dropped": vs.dropped, "timings": vs.timings, "weights": tt.source,
                "next": f"voyager-trellis refine --from {state} --pick <index>"}
    rows = []
    vs = tt.variations(a.image, n=a.variations, seed=a.seed, ss_steps=a.ss_steps, shape_steps=a.shape_steps,
                       cfg=a.cfg)
    for v in vs.variations:
        rows.append(tt.refine(vs, v.index, path=os.path.join(a.out, f"asset_{v.index:02d}.glb"),
                              resolution=a.resolution, cfg=a.cfg, target_tris=a.target_tris, tex_size=a.tex_size))
    return {"command": "generate", "mode": "full", "assets": rows, "dropped": vs.dropped,
            "variation_timings": vs.timings, "weights": tt.source}


def cmd_refine(a):
    tt = _load(a)
    if a.from_:
        src, index = a.from_, a.pick
    elif a.image:
        src, index = a.image, None
    else:
        raise SystemExit("refine needs --from variations.pt --pick K, or an image (+ --seed)")
    out = a.out or (os.path.join(os.path.dirname(a.from_), f"refined_{a.pick:02d}.glb") if a.from_ else "refined.glb")
    r = tt.refine(src, index=index, path=out, resolution=a.resolution, hr_steps=a.hr_steps, tex_steps=a.tex_steps,
                  cfg=a.cfg, target_tris=a.target_tris, tex_size=a.tex_size, seed=a.seed)
    return {"command": "refine", **r, "weights_info": tt.source}


def cmd_info(a):
    from . import __version__
    from . import export as X
    from . import weights as W
    try:
        res = W.resolve(a.repo)
        w = {"repo": res["repo"], "is_fallback": res["is_fallback"]}
    except Exception as e:  # noqa: BLE001
        w = {"error": str(e)[:300]}
    return {"command": "info", "version": __version__, "weights": w, "export_backend": X.backend_name()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="voyager-trellis", description="TRELLIS.2-Turbo: image -> 3D variations / GLB")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="image -> N variations (--preview) or N full GLBs")
    g.add_argument("image")
    g.add_argument("--variations", "-n", type=int, default=None, help="default: 10 with --preview, else 1")
    g.add_argument("--preview", action="store_true", help="previews only (fast); refine the pick afterwards")
    g.add_argument("--color", action="store_true", help="vertex-colour previews (runs the texture flow at 512)")
    g.add_argument("--glb", action="store_true", help="also write a light preview GLB per variation")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="voyager_out")
    g.add_argument("--ss-steps", type=int, default=None)
    g.add_argument("--shape-steps", type=int, default=None)
    g.add_argument("--resolution", type=int, choices=[512, 1024], default=1024)
    g.add_argument("--target-tris", type=int, default=700000)
    g.add_argument("--tex-size", type=int, default=2048)
    _common(g)
    r = sub.add_parser("refine", help="variation -> full textured GLB")
    r.add_argument("image", nargs="?", help="image (with --seed) instead of --from")
    r.add_argument("--from", dest="from_", default=None, help="variations.pt written by generate --preview")
    r.add_argument("--pick", type=int, default=0, help="variation index (the #k label in grid.png)")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--resolution", type=int, choices=[512, 1024], default=1024)
    r.add_argument("--hr-steps", type=int, default=None)
    r.add_argument("--tex-steps", type=int, default=None)
    r.add_argument("--target-tris", type=int, default=700000)
    r.add_argument("--tex-size", type=int, default=2048)
    _common(r)
    i = sub.add_parser("info", help="resolved weights repo and export backend (no GPU)")
    i.add_argument("--repo", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "generate" and a.variations is None:
        a.variations = 10 if a.preview else 1
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
    res = {"generate": cmd_generate, "refine": cmd_refine, "info": cmd_info}[a.cmd](a)
    print(json.dumps(res, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
