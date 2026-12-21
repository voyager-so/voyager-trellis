---
name: voyager-trellis
description: Turn a single object image into 3D with TRELLIS.2-Turbo via the `voyager-trellis` CLI - fast untextured previews of many variations, then a full textured GLB for the chosen one. Use when the user wants a 3D model / GLB / game asset from an image, wants several 3D options to choose from, or asks for image-to-3D. Not for scenes, people rigs, text-to-3D without an image, or editing an existing mesh.
---

# voyager-trellis (TRELLIS.2-Turbo image to 3D)

Two steps, always in this order:

1. **Variations** (cheap, seconds): `generate --preview` makes N untextured previews of one image and a contact
   sheet (`grid.png`). Look at the grid (or show it to the user) and pick one.
2. **Refine** (the expensive part): `refine --pick K` turns that one variation into a textured GLB. It continues the
   exact preview you picked, so the GLB matches the thumbnail.

```bash
voyager-trellis generate chair.png --variations 10 --preview --out out/chair
# -> out/chair/grid.png (labels "#k seed s"), variation_XX.png, variations.pt; JSON on stdout
voyager-trellis refine --from out/chair/variations.pt --pick 3 --out out/chair/chair.glb
# -> textured GLB (700k target triangles, 2048 px PBR textures by default); JSON on stdout with timings
```

Every command prints **one JSON line on stdout** (paths, kept/dropped variations, timings, which weights were
used). Parse that instead of scraping logs (logs go to stderr).

## When to use what

| situation | command |
|---|---|
| user wants options / "a few versions" / unsure what they want | `generate --variations 10 --preview`, show `grid.png`, then `refine --pick K` |
| user wants one asset, no choosing | `generate img.png --out dir` (1 variation, refined straight to `asset_00.glb`) |
| need colour in the previews | add `--color` (runs the texture flow at 512; a bit slower) |
| need preview meshes as files (e.g. to drop into an engine) | add `--glb` (light vertex-colour/grey GLBs, ~20k tris each) |
| want to reproduce a variation later without the `.pt` | `refine img.png --seed S` (S = seed shown in the grid label) |
| low-poly textured preview | add `--target-tris 50000` to `generate` or `refine` |
| lighter / faster final asset | `refine ... --resolution 512 --target-tris 20000 --tex-size 1024` |
| small GPU (8-16 GB) | add `--low-vram` (stage-by-stage offload, ~3 GB peak, slower) |
| check setup without a GPU job | `voyager-trellis info` |

Pick index = the `#k` label in the grid, not the tile position: empty or degenerate variations are dropped (listed
in `dropped`), so labels can skip numbers.

## Input images

- One object, centred, not cut off by the frame. Plain or transparent background is best; otherwise the background is
  removed automatically (BiRefNet).
- Product shots, concept art, renders and sprites work. Multi-object scenes, interiors, landscapes and people with
  complex clothing work poorly.
- Back sides are invented. If the back matters, say so to the user rather than over-promising.

## Limits (be honest with the user about these)

- **GPU required**: NVIDIA with CUDA; 24 GB comfortable, 16 GB with `--low-vram`. No Apple Silicon / CPU path.
- **Cold start**: each CLI call loads ~16 GB of weights (about 1-2 min) before any work. For many images, use the
  Python API in one process (`TrellisTurbo.from_pretrained()` once, then `.variations()` / `.refine()` in a loop).
- **Speed (warm, H100)**: see the timings in the JSON; previews are seconds, refine is dominated by export.
- **Weights**: default repo `voyager-so/TRELLIS.2-Turbo`; if unavailable it falls back to `microsoft/TRELLIS.2-4B`
  with 4-step settings (faster but visibly lower quality than the distilled weights; the JSON says
  `"is_fallback": true`). The image encoder is Meta's DINOv3: the user must have accepted its licence on Hugging Face
  (gated repo) and be logged in (`hf auth login`), or set `VOYAGER_TRELLIS_DINOV3` to a mirror they are allowed to use.
- **Output**: GLB only (glTF 2.0, Y up, PBR base colour + metallic/roughness). Not rigged, not UV-optimised for hand
  painting, scale is normalised to a ~1 unit box.
- **Licence**: our weights and code are MIT; TRELLIS.2 is MIT; DINOv3 has its own licence. Generated assets are the
  user's.

## Python API

```python
from voyager_trellis import TrellisTurbo
tt = TrellisTurbo.from_pretrained()                 # once per process
vs = tt.variations("chair.png", n=10, seed=0)       # VariationSet; vs.grid_image().save("grid.png")
r = tt.refine(vs, index=3, path="chair.glb")        # dict(path, timings, ...)
```

## Troubleshooting

- `GatedRepoError` / 401 for `facebook/dinov3-...`: accept the DINOv3 licence on its HF page and log in.
- `all N sparse structures empty/degenerate`: try another `--seed`, or a cleaner image (single object, tighter crop).
- CUDA OOM: `--low-vram`, fewer `--variations`, or `--resolution 512`.
- `ModuleNotFoundError: trellis2`: TRELLIS.2's code and CUDA extensions are not installed (see the package README).
