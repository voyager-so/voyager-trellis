"""GPU texture fill for UV atlases (replaces the CPU cv2.inpaint(TELEA) over the whole background).

Push-pull: build a mask-weighted mip pyramid (each level averages only filled texels), then fill the empty texels of
every level from the bilinearly upsampled coarser level. Every empty texel ends up with a smooth extension of the
nearest charts, so bilinear filtering and mip-mapping never pull in black at the seams. ~1 ms per 2048² on an H100.
"""
import torch
import torch.nn.functional as Fn


def push_pull(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """img (C, H, W) float, mask (H, W) bool (True = valid texel) -> filled (C, H, W)."""
    w = mask.float()[None]
    c = img * w
    pyr = []
    while True:
        pyr.append((c, w))
        if min(c.shape[-2:]) <= 1:
            break
        # pad to even size so each coarse texel covers exactly 2x2
        H, W = c.shape[-2:]
        if H % 2 or W % 2:
            c = Fn.pad(c, (0, W % 2, 0, H % 2))
            w = Fn.pad(w, (0, W % 2, 0, H % 2))
        cs = Fn.avg_pool2d(c[None], 2)[0]
        ws = Fn.avg_pool2d(w[None], 2)[0]
        c, w = cs, ws
    # normalise each level to a colour where w > 0
    cur = None
    for c, w in reversed(pyr):
        col = c / w.clamp_min(1e-8)
        if cur is None:
            cur = col
            continue
        up = Fn.interpolate(cur[None], scale_factor=2, mode="bilinear", align_corners=False)[0]
        up = up[:, :col.shape[1], :col.shape[2]]
        if up.shape[1:] != col.shape[1:]:
            up = Fn.interpolate(cur[None], size=col.shape[1:], mode="bilinear", align_corners=False)[0]
        cur = torch.where(w > 0, col, up)
    return torch.where(mask[None], img, cur)
