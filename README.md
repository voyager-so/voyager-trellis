# voyager-trellis

Generate ten 3D previews from one image using the TRELLIS.2-Turbo CLI or Python API, then refine your pick into a textured GLB. Get the [TRELLIS.2-Turbo weights](https://huggingface.co/voyager-so/TRELLIS.2-Turbo) or try the hosted version at [Voyager](https://voyager.so).

## Triangle budget

Textured GLBs target **700,000 triangles** with 2048² textures. The final count depends on the mesh.
Pass `--target-tris 50000` to `generate` or `refine` for a faster, low-poly preview.
Smooth surfaces can look faceted at this setting.

## Install

Use Python 3.10 or later and an NVIDIA CUDA environment. Follow Microsoft's TRELLIS.2 setup for PyTorch and the matching CUDA extensions, and make `trellis2` importable in that environment. [Microsoft TRELLIS.2 setup](https://github.com/microsoft/TRELLIS.2)

```bash
python -m pip install 'voyager-trellis[export]'
hf auth login
```

The `export` extra enables fast GLB export. Accept the DINOv3 licence on Hugging Face for the default image encoder. [DINOv3 model and licence](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

## Quickstart

```bash
voyager-trellis info
voyager-trellis generate chair.png --variations 10 --preview --out out/chair
voyager-trellis refine --from out/chair/variations.pt --pick 3
```

Choose the index from `out/chair/grid.png`. The example writes `out/chair/refined_03.glb`. The `info` command shows whether Turbo weights or the Microsoft fallback are selected.

```python
from voyager_trellis import TrellisTurbo

turbo = TrellisTurbo.from_pretrained()
variations = turbo.variations("chair.png", n=10)
variations.grid_image().save("grid.png")
turbo.refine(variations, index=3, path="chair.glb")
```

## Credits

The package code is [MIT licensed](LICENSE). Voyager builds on Microsoft TRELLIS.2 (MIT) and credits SMD-TRELLIS.2 for the merged 1024 shape LoRA. Voyager has no affiliation with or endorsement from Microsoft. [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) · [SMD-TRELLIS.2](https://huggingface.co/zjwfufu/SMD-TRELLIS.2) · [Model and licence details](https://huggingface.co/voyager-so/TRELLIS.2-Turbo)
