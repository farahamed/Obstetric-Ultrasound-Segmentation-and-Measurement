"""Seg-Grad-CAM and occlusion sensitivity for fetal-head segmentation networks.

Seg-Grad-CAM (Vinogradova et al., AAAI 2020) adapts Grad-CAM to segmentation. Instead of the
score of one class, the target is the *sum of the output logits over a set of pixels* M:

    y = sum_{(u,v) in M} logit(u, v)

The gradient of y with respect to the feature maps A^k of a chosen layer is averaged over space
to give one weight per channel, and the map is ReLU(sum_k w_k A^k), upsampled to the image.

Two target regions are used here:
* ``"mask"``     M = predicted head pixels       -> "what drives the network to say head here?"
* ``"boundary"`` M = a thin ring on the predicted contour -> "what drives the *edge*?", which is
  what the HC measurement depends on.

Occlusion sensitivity is model-agnostic: a grey patch is slid over the input and the change in
the *final measured HC* (after the full postprocessing chain) is recorded per patch.

Important limitation (stated in the report): these maps show which input regions influence the
output of this network. They do not prove that the network is clinically correct.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


def default_target_layers(model: nn.Module) -> List[str]:
    """Reasonable Grad-CAM layers for the two architectures used in this project."""
    names = dict(model.named_modules())
    if "encoder.layer3" in names:  # ResNet34UNet
        return ["encoder.layer3", "encoder.layer4", "dec2"]
    return ["enc4", "bottleneck", "dec3"]  # baseline UNet


def _get_module(model: nn.Module, name: str) -> nn.Module:
    modules = dict(model.named_modules())
    if name not in modules:
        raise KeyError(f"Layer '{name}' not found. Available: {list(modules)[:30]}...")
    return modules[name]


def boundary_ring(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Thin band (in network pixels) around the contour of a binary mask."""
    mask = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    return (cv2.dilate(mask, k) - cv2.erode(mask, k)) > 0


class SegGradCAM:
    """Seg-Grad-CAM for a single-channel segmentation network that outputs logits."""

    def __init__(self, model: nn.Module, layer_name: str):
        self.model = model.eval()
        self.layer_name = layer_name
        self._acts: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None
        layer = _get_module(model, layer_name)
        self._h1 = layer.register_forward_hook(self._save_act)

    def _save_act(self, _m, _inp, out):
        self._acts = out
        if out.requires_grad:  # skip plain no-grad forward passes (e.g. occlusion runs)
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grads = grad

    def remove(self) -> None:
        self._h1.remove()

    def __call__(
        self, x: torch.Tensor, target: str = "mask", threshold: float = 0.5, ring_width: int = 3
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (cam in [0,1] at input resolution, probability map) for one image ``x`` (1x1xHxW)."""
        x = x.clone().requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)  # 1x1xHxW
            prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
            pred = prob >= threshold
            if target == "boundary":
                region = boundary_ring(pred, ring_width)
            elif target == "mask":
                region = pred
            else:
                raise ValueError("target must be 'mask' or 'boundary'")
            if region.sum() == 0:  # nothing predicted: fall back to the whole image
                region = np.ones_like(pred, dtype=bool)
            m = torch.from_numpy(region.astype(np.float32)).to(logits.device)
            score = (logits[0, 0] * m).sum()
            score.backward()

        acts = self._acts.detach()[0]  # C x h x w
        grads = self._grads.detach()[0]
        weights = grads.mean(dim=(1, 2))  # one weight per channel
        cam = torch.relu((weights[:, None, None] * acts).sum(dim=0)).cpu().numpy()
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]), interpolation=cv2.INTER_LINEAR)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.astype(np.float32), prob


def cam_energy_inside(cam: np.ndarray, region: np.ndarray) -> float:
    """Fraction of total CAM energy that falls inside ``region`` (a simple, honest summary)."""
    tot = float(cam.sum())
    return float(cam[region].sum() / tot) if tot > 0 else float("nan")


@torch.no_grad()
def occlusion_hc_sensitivity(
    model: nn.Module,
    img_net: np.ndarray,
    orig_hw: Tuple[int, int],
    pixel_size_mm: float,
    threshold: float = 0.5,
    patch: int = 32,
    stride: int = 32,
    fill: Optional[float] = None,
    batch: int = 16,
) -> Dict[str, object]:
    """Slide a grey patch over the network input and record |HC change| (mm) per patch position.

    ``img_net`` is the uint8 network-sized input. The full Phase 2 postprocessing chain
    (upsample to native size, threshold, closing, largest component, ellipse, Ramanujan) is used
    so that the map is in the unit that matters clinically: millimetres of HC.
    """
    from src.postprocessing.ellipse_fitting import fit_ellipse_and_measure_hc

    device = next(model.parameters()).device
    h, w = img_net.shape
    oh, ow = orig_hw
    base = img_net.astype(np.float32) / 255.0
    fill_val = float(base.mean()) if fill is None else fill

    def hc_from_batch(arr: np.ndarray) -> List[float]:
        x = torch.from_numpy(arr[:, None]).to(device)
        probs = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
        out = []
        for p in probs:
            p_nat = cv2.resize(p, (ow, oh), interpolation=cv2.INTER_LINEAR)
            meas = fit_ellipse_and_measure_hc(
                p_nat, pixel_size_x_mm=pixel_size_mm, threshold=threshold, morph_close_kernel=7
            )
            out.append(float(meas.hc_mm) if meas.success else float("nan"))
        return out

    hc_ref = hc_from_batch(base[None])[0]
    ys = list(range(0, h - patch + 1, stride))
    xs = list(range(0, w - patch + 1, stride))
    coords = [(y, x) for y in ys for x in xs]
    deltas = np.zeros((len(ys), len(xs)), dtype=np.float32)
    for i in range(0, len(coords), batch):
        chunk = coords[i : i + batch]
        arr = np.repeat(base[None], len(chunk), axis=0)
        for j, (y, x) in enumerate(chunk):
            arr[j, y : y + patch, x : x + patch] = fill_val
        for (y, x), hc in zip(chunk, hc_from_batch(arr)):
            d = abs(hc - hc_ref) if np.isfinite(hc) else np.nan
            deltas[ys.index(y), xs.index(x)] = d
    heat = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for (yi, y) in enumerate(ys):
        for (xi, x) in enumerate(xs):
            v = deltas[yi, xi]
            heat[y : y + patch, x : x + patch] += 0 if np.isnan(v) else v
            count[y : y + patch, x : x + patch] += 1
    heat = heat / np.maximum(count, 1)
    return {"hc_ref_mm": hc_ref, "grid": deltas, "heatmap_mm": heat, "patch": patch, "stride": stride}
