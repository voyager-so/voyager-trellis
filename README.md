# voyager-trellis

TRELLIS.2-Turbo from the command line and Python: **10 image-to-3D variations in one batch, then refine the one you
like into a textured GLB.**

```bash
voyager-trellis generate chair.png --variations 10 --preview --out out/chair   # grid.png + variations.pt
voyager-trellis refine --from out/chair/variations.pt --pick 3                 # out/chair/refined_03.glb
```

```python
from voyager_trellis import TrellisTurbo
tt = TrellisTurbo.from_pretrained()            # voyager-so/TRELLIS.2-Turbo
vs = tt.variations("chair.png", n=10)
vs.grid_image().save("grid.png")
tt.refine(vs, index=3, path="chair.glb")
```

## How it works

- **Weights** come from a Hugging Face repo id or a local dir: `--repo` / `VOYAGER_TRELLIS_REPO`, default
  `voyager-so/TRELLIS.2-Turbo` (original `pipeline.json` layout). Until that repo exists, or if it is unreachable,
  it falls back to `microsoft/TRELLIS.2-4B` with our fast settings (4 steps per flow, guidance 1). `voyager-trellis
  info` shows which one you get.
- **Variations** run the sparse-structure and 512 shape flows for all N seeds in one batch (variation *k* uses seed
  *seed + k*), drop empty or degenerate structures instead of failing, decode each and render a preview.
  `--color` also runs the 512 texture flow.
- **Refine** continues the picked variation's own 512 shape latent through the 1024 cascade (or stays at 512), runs
  the texture flow and exports a GLB with our fast exporter (`turbo/export`, vendored at release; falls back to
  TRELLIS.2's stock `o_voxel` exporter).
- Background removal uses a fixed [BiRefNet snapshot (MIT)](https://huggingface.co/ZhengPeng7/BiRefNet/tree/ee8863f3d5a45cee9a24359528309b5b8b8ced06).

## Triangle budget

Textured GLBs target **700,000 triangles** with 2048² textures. The final count depends on the mesh.
Pass `--target-tris 50000` to `generate` or `refine` for a low-poly preview.
Smooth surfaces can look faceted at this setting.

## Install

TRELLIS.2's code and CUDA extensions are not on PyPI and must match your torch/CUDA build:

```bash
# 1. torch with CUDA, then TRELLIS.2 (github.com/microsoft/TRELLIS.2: setup.sh builds o-voxel, CuMesh, FlexGEMM,
#    nvdiffrast, flash-attn); make `trellis2` importable (pip install -e or PYTHONPATH)
# 2. this package, with the fast-export extras
pip install "voyager-trellis[export] @ git+https://github.com/voyager-so/voyager-trellis"
# 3. DINOv3 is gated: accept Meta's licence on huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m, then
hf auth login
```

| env var | meaning |
|---|---|
| `VOYAGER_TRELLIS_REPO` | weights repo id or local dir |
| `VOYAGER_TRELLIS_DINOV3` | DINOv3 repo override (default: the official gated repo) |
| `VOYAGER_TRELLIS_REMBG` | background-removal model (default `ZhengPeng7/BiRefNet`) |
| `VOYAGER_TRELLIS_CACHE` | where patched configs go (default `~/.cache/voyager_trellis`) |

## Requirements and limits

NVIDIA GPU. All models resident: ~18 GB peak (24 GB cards). `--low-vram`: ~3 GB peak, slower. Each CLI call loads the
weights (~1-2 min); batch work should use the Python API in one process. See `skill/SKILL.md` for agent usage.

MIT licence (code). Weights: see the model card. DINOv3 has its own licence.
