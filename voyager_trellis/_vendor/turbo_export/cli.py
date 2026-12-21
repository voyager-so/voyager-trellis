"""CLI: export a saved TRELLIS.2 decoded output (.pt dict with vertices/faces/coords/attrs/voxel_size) to GLB.

    python -m turbo.export decoded.pt out.glb [--mode full|preview] [--target-tris 700000] [--tex-size 2048]
                                              [--format png|jpg] [--no-remesh] [--remesh-res 512] [--timings]
Save a decoded output from Python with turbo.export.cli.save_decoded(mesh, "decoded.pt").
"""
import argparse
import json
import time

import torch


def save_decoded(mesh, path):
    """Save a trellis2 MeshWithVoxel (or compatible) so the CLI can export it later."""
    from . import unpack_decoded
    d = unpack_decoded(mesh, device="cpu")
    torch.save({"vertices": d["V"], "faces": d["F"], "coords": d["coords"].int(), "attrs": d["attrs"].half(),
                "voxel_size": d["voxel_size"], "origin": d["origin"].tolist(), "voxel_shape": d["grid"],
                "layout": {k: [v.start, v.stop] for k, v in d["layout"].items()}}, path)


def load_decoded(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if "layout" in d and d["layout"] and isinstance(next(iter(d["layout"].values())), (list, tuple)):
        d["layout"] = {k: slice(*v) for k, v in d["layout"].items()}
    return d


def main(argv=None):
    from . import export_glb
    ap = argparse.ArgumentParser(prog="python -m turbo.export", description=__doc__.split("\n")[0])
    ap.add_argument("decoded")
    ap.add_argument("out")
    ap.add_argument("--mode", default="full", choices=["full", "preview"])
    ap.add_argument("--target-tris", type=int, default=700000)
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--format", default="png", choices=["png", "jpg"])
    ap.add_argument("--png-level", type=int, default=1)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--no-remesh", action="store_true")
    ap.add_argument("--remesh-res", type=int, default=512, help="cap of the remesh grid (0 = voxel grid resolution)")
    ap.add_argument("--no-project", action="store_true")
    ap.add_argument("--simplify", default="auto", choices=["auto", "cumesh", "meshopt"])
    ap.add_argument("--uv", default="auto", choices=["auto", "cumesh", "xatlas"])
    ap.add_argument("--timings", action="store_true")
    a = ap.parse_args(argv)
    d = load_decoded(a.decoded)
    tim = {} if a.timings else None
    t0 = time.perf_counter()
    export_glb(d, a.out, mode=a.mode, target_tris=a.target_tris, tex_size=a.tex_size, tex_format=a.format,
               png_level=a.png_level, jpeg_quality=a.jpeg_quality, remesh=not a.no_remesh, remesh_res=a.remesh_res or None,
               project=not a.no_project, simplify_backend=a.simplify, uv_backend=a.uv, timings=tim)
    print(f"wrote {a.out} in {time.perf_counter() - t0:.2f}s")
    if tim:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tim.items()}, indent=1))


if __name__ == "__main__":
    main()
