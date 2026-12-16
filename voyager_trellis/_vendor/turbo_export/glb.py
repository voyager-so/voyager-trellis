"""Minimal glTF 2.0 binary (GLB) writer + fast texture encoding. No trimesh/PIL on the hot path.

Image formats: "png" (OpenCV/libpng, zlib level `png_level`, 1 = fast), "jpg" (nvJPEG on the GPU via
torchvision.io.encode_jpeg, OpenCV on the CPU otherwise). The two textures are encoded concurrently in threads
(OpenCV and nvJPEG release the GIL).
"""
import json
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

_POOL = ThreadPoolExecutor(max_workers=4)


def encode_image(img, fmt="png", png_level=1, jpeg_quality=90):
    """img: (H, W, C) uint8 torch tensor (any device) or numpy array, C in {1, 3, 4}. -> (bytes, mime)."""
    if fmt in ("jpg", "jpeg"):
        if torch.is_tensor(img) and img.is_cuda and img.shape[-1] == 3:
            try:
                from torchvision.io import encode_jpeg
                return encode_jpeg(img.permute(2, 0, 1).contiguous(), quality=jpeg_quality).cpu().numpy().tobytes(), "image/jpeg"
            except Exception:  # noqa: BLE001  (old torchvision without CUDA encode)
                pass
        import cv2
        a = img.cpu().numpy() if torch.is_tensor(img) else img
        ok, buf = cv2.imencode(".jpg", a[..., ::-1] if a.shape[-1] == 3 else a, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        return buf.tobytes(), "image/jpeg"
    import cv2
    a = img.cpu().numpy() if torch.is_tensor(img) else img
    if a.shape[-1] == 3:
        a = a[..., ::-1]
    elif a.shape[-1] == 4:
        a = a[..., [2, 1, 0, 3]]
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(a), [cv2.IMWRITE_PNG_COMPRESSION, int(png_level)])
    return buf.tobytes(), "image/png"


def encode_images_async(imgs, **kw):
    return [_POOL.submit(encode_image, im, **kw) for im in imgs]


def _pad4(b, fill=b"\x00"):
    return b + fill * ((4 - len(b) % 4) % 4)


def build_glb(positions, indices, normals=None, uvs=None, colors=None, images=None, base_color_factor=(1, 1, 1, 1),
              metallic_factor=1.0, roughness_factor=1.0, double_sided=False, generator="turbo.export"):
    """positions/normals (N, 3) float32, uvs (N, 2) float32 (glTF convention: v = 0 at the image top),
    colors (N, 4) float32 linear (stored as normalised uint8: the most widely supported COLOR_0 form), indices (M, 3).
    images: None or [(base_bytes, mime), (mr_bytes or None, mime)]. -> GLB bytes."""
    positions = np.ascontiguousarray(positions, np.float32)
    n = len(positions)
    idx = np.ascontiguousarray(indices).reshape(-1)
    idx = idx.astype(np.uint16 if n < 65536 else np.uint32)
    bin_parts, views, accessors = [], [], []
    off = 0

    def add_view(data, target=None):
        nonlocal off
        b = data if isinstance(data, bytes) else data.tobytes()
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            v["target"] = target
        views.append(v)
        b = _pad4(b)
        bin_parts.append(b)
        off += len(b)
        return len(views) - 1

    def add_acc(arr, ctype, typ, target, normalized=False, minmax=False):
        a = {"bufferView": add_view(arr, target), "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        accessors.append(a)
        return len(accessors) - 1

    attrs = {"POSITION": add_acc(positions, 5126, "VEC3", 34962, minmax=True)}
    if normals is not None:
        attrs["NORMAL"] = add_acc(np.ascontiguousarray(normals, np.float32), 5126, "VEC3", 34962)
    if uvs is not None:
        attrs["TEXCOORD_0"] = add_acc(np.ascontiguousarray(uvs, np.float32), 5126, "VEC2", 34962)
    if colors is not None:
        c8 = np.ascontiguousarray(np.clip(np.asarray(colors) * 255 + 0.5, 0, 255).astype(np.uint8))
        attrs["COLOR_0"] = add_acc(c8, 5121, "VEC4", 34962, normalized=True)
    ia = {"bufferView": add_view(idx, 34963), "componentType": 5123 if idx.dtype == np.uint16 else 5125,
          "count": int(idx.size), "type": "SCALAR"}
    accessors.append(ia)
    pbr = {"baseColorFactor": [float(x) for x in base_color_factor], "metallicFactor": float(metallic_factor),
           "roughnessFactor": float(roughness_factor)}
    gl = {"asset": {"version": "2.0", "generator": generator}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0}], "buffers": [], "bufferViews": views, "accessors": accessors}
    if images:
        gl["images"], gl["textures"] = [], []
        gl["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        for slot, (data, mime) in zip(("baseColorTexture", "metallicRoughnessTexture"), images):
            if data is None:
                continue
            gl["images"].append({"bufferView": add_view(data), "mimeType": mime})
            gl["textures"].append({"sampler": 0, "source": len(gl["images"]) - 1})
            pbr[slot] = {"index": len(gl["textures"]) - 1}
    gl["materials"] = [{"pbrMetallicRoughness": pbr, "doubleSided": bool(double_sided), "alphaMode": "OPAQUE"}]
    gl["meshes"] = [{"primitives": [{"attributes": attrs, "indices": len(accessors) - 1, "material": 0, "mode": 4}]}]
    binb = b"".join(bin_parts)
    gl["buffers"] = [{"byteLength": len(binb)}]
    js = _pad4(json.dumps(gl, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(binb)
    return b"".join([struct.pack("<III", 0x46546C67, 2, total), struct.pack("<II", len(js), 0x4E4F534A), js,
                     struct.pack("<II", len(binb), 0x004E4942), binb])
