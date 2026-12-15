# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Video TAA + DLAA post-processing filters
# AI-assisted


from __future__ import annotations

from typing import Mapping, Optional

import torch
import torch.nn.functional as F

if __package__:
    from .model import DLAANet
    from .utils import LUMA_WEIGHTS, clamp01
else:
    from model import DLAANet
    from utils import LUMA_WEIGHTS, clamp01


def rgb_luma(image: torch.Tensor) -> torch.Tensor:
    r, g, b = LUMA_WEIGHTS
    luma = torch.add(image[:, 0:1] * r, image[:, 1:2], alpha=g)
    return torch.add(luma, image[:, 2:3], alpha=b)


def pixel_grid(image: torch.Tensor, cache: Optional[dict]) -> torch.Tensor:
    b, _, h, w = image.shape
    key = ("pixels", h, w, image.device, image.dtype)
    if cache is not None and key in cache:
        grid = cache[key]
    else:
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=image.device, dtype=image.dtype) + 0.5) * (2.0 / h)
            - 1,
            (torch.arange(w, device=image.device, dtype=image.dtype) + 0.5) * (2.0 / w)
            - 1,
            indexing="ij",
        )
        grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
        if cache is not None:
            cache[key] = grid
    return grid.expand(b, -1, -1, -1)


class ImageFeatures:
    """Luma, edges and local averages for one pass input."""

    def __init__(
        self,
        image: torch.Tensor,
        net: Optional[DLAANet],
        sobel_kernel: Optional[torch.Tensor] = None,
    ) -> None:
        self.image = image
        self.net = net
        self.sobel_kernel = sobel_kernel
        self._luma: Optional[torch.Tensor] = None
        self._luma_edge: Optional[tuple] = None
        self._blurs: dict[int, torch.Tensor] = {}

    def luma(self) -> torch.Tensor:
        if self._luma is None:
            self._luma = rgb_luma(self.image)
        return self._luma

    def luma_edge(self, return_grad: bool = False) -> tuple:
        if self._luma_edge is None:
            kernel = self.sobel_kernel
            if kernel is None:
                kernel = torch.cat((self.net.sobel_x, self.net.sobel_y), dim=0)
            gradients = F.conv2d(
                F.pad(self.luma(), (1, 1, 1, 1), mode="replicate"), kernel
            )
            sx, sy = gradients[:, :1], gradients[:, 1:2]
            edge = torch.sqrt(sx * sx + sy * sy + 1e-6)
            self._luma_edge = (self.luma(), edge, sx, sy)
        return self._luma_edge if return_grad else self._luma_edge[:2]

    def blur(self, kernel_size: int) -> torch.Tensor:
        if kernel_size not in self._blurs:
            pad = kernel_size // 2
            mode = "reflect" if min(self.image.shape[-2:]) > pad else "replicate"
            self._blurs[kernel_size] = F.avg_pool2d(
                F.pad(self.image, [pad] * 4, mode=mode), kernel_size, stride=1
            )
        return self._blurs[kernel_size]


def image_features(
    image: torch.Tensor, net: Optional[DLAANet], cached: Optional[ImageFeatures] = None
) -> ImageFeatures:
    if cached is not None and cached.image is image and cached.net is net:
        return cached
    kernel = cached.sobel_kernel if cached is not None and cached.net is net else None
    return ImageFeatures(image, net, kernel)


def fine_line_aa(
    image: torch.Tensor,
    net: Optional[DLAANet],
    strength: float,
    features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    features = image_features(image, net, features)
    luma, edge = features.luma_edge()

    dark_mask = torch.sigmoid(
        (settings["detail_fine_line_dark_threshold"] - luma)
        * settings["fine_line_dark_slope"]
    )

    edge_mask = torch.sigmoid(
        (edge - settings["detail_fine_line_edge_threshold"])
        * settings["edge_aa_slope"]
    )

    local_avg = features.blur(3)
    fine_detail = rgb_luma((image - local_avg).abs())

    detail_mask = torch.sigmoid(
        (fine_detail - settings["detail_shimmer_threshold"])
        * settings["detail_shimmer_slope"]
    )

    line_mask = (dark_mask * edge_mask * detail_mask).clamp(0.0, 1.0)

    blur_strength = clamp01(settings["detail_fine_line_blur_strength"])

    aa_target = torch.lerp(
        image,
        local_avg,
        blur_strength,
    )

    blend = (line_mask * strength).clamp(0.0, 1.0)

    return torch.lerp(image, aa_target, blend).clamp(0.0, 1.0)


def specular_detail(
    image: torch.Tensor,
    net: Optional[DLAANet],
    highlight_mask: Optional[torch.Tensor],
    strength: float,
    features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    features = image_features(image, net, features)
    luma, edge = features.luma_edge()

    local_avg = features.blur(3)

    spec_residual = (image - local_avg).clamp(min=0.0)
    spec_residual = spec_residual.clamp(max=settings["detail_specular_limit"])

    bright_mask = torch.sigmoid(
        (luma - settings["detail_specular_threshold"])
        * settings["detail_specular_slope"]
    )

    clip_protect = 1.0 - torch.sigmoid(
        (luma - settings["specular_clip_luma"])
        * settings["specular_clip_slope"]
    )

    edge_mask = torch.sigmoid(
        (edge - settings["specular_edge_threshold"])
        * settings["specular_edge_slope"]
    )
    edge_mix = torch.lerp(
        torch.ones_like(edge_mask),
        edge_mask,
        settings["detail_specular_edge_boost"],
    )

    spec_mask = (bright_mask * clip_protect * edge_mix).clamp(0.0, 1.0)

    if highlight_mask is not None:
        spec_mask = spec_mask * (
            1.0 - highlight_mask * settings["specular_highlight_suppression"]
        )

    return (image + spec_residual * spec_mask * strength).clamp(0.0, 1.0)


def micro_contrast(
    image: torch.Tensor,
    highlight_mask: Optional[torch.Tensor],
    strength: float,
    net: Optional[DLAANet] = None,
    features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    radius = int(settings["detail_micro_contrast_radius"])
    radius = max(3, radius)

    if radius % 2 == 0:
        radius += 1

    features = image_features(image, net, features)
    local_avg = features.blur(radius)

    residual = image - local_avg
    residual = residual.clamp(
        -settings["detail_micro_contrast_limit"],
        settings["detail_micro_contrast_limit"],
    )

    detail_energy = rgb_luma(residual.abs())

    detail_mask = torch.sigmoid(
        (detail_energy - settings["micro_detail_threshold"])
        * settings["micro_detail_slope"]
    )

    if highlight_mask is not None:
        protect = (
            1.0
            - highlight_mask
            * settings["detail_micro_contrast_highlight_protect"]
        )
    else:
        luma = features.luma()
        protect = (
            1.0
            - torch.sigmoid(
                (luma - settings["micro_highlight_luma"])
                * settings["micro_highlight_slope"]
            )
            * settings["detail_micro_contrast_highlight_protect"]
        )

    out = image + residual * detail_mask * protect * strength

    return torch.clamp(out, 0.0, 1.0)


def edge_dehalo(
    image: torch.Tensor,
    net: Optional[DLAANet],
    strength: float,
    features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    features = image_features(image, net, features)
    luma, edge = features.luma_edge()

    edge_mask = torch.sigmoid(
        (edge - settings["detail_dehalo_threshold"])
        * settings["edge_sharp_slope"]
    )

    local_avg = features.blur(5)

    halo_residual = image - local_avg

    bright_halo = halo_residual.clamp(min=0.0)
    dark_halo = (-halo_residual).clamp(min=0.0)

    dark_protect = torch.sigmoid(
        (settings["dehalo_dark_protect_luma"] - luma)
        * settings["dehalo_protect_slope"]
    )
    light_protect = torch.sigmoid(
        (luma - settings["dehalo_light_protect_luma"])
        * settings["dehalo_protect_slope"]
    )

    bright_reduce = (
        bright_halo
        * edge_mask
        * strength
        * (1.0 - light_protect * settings["detail_dehalo_light_protect"])
    )

    dark_reduce = (
        dark_halo
        * edge_mask
        * strength
        * (1.0 - dark_protect * settings["detail_dehalo_dark_protect"])
    )

    out = image - bright_reduce + dark_reduce

    return torch.clamp(out, 0.0, 1.0)


def chroma_edge_cleanup(
    image: torch.Tensor,
    net: Optional[DLAANet],
    strength: float,
    features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    luma, edge = image_features(image, net, features).luma_edge()

    edge_mask = torch.sigmoid(
        (edge - settings["detail_chroma_edge_threshold"])
        * settings["edge_aa_slope"]
    )

    chroma = image - luma

    chroma_blur = ImageFeatures(chroma, net).blur(3)

    chroma_delta = chroma_blur - chroma
    chroma_residual = rgb_luma(chroma_delta.abs())
    chroma_amount = rgb_luma(chroma.abs())

    chroma_mask = torch.sigmoid(
        (chroma_amount - settings["detail_chroma_saturation_threshold"])
        * settings["chroma_saturation_slope"]
    )

    fringe_mask = torch.sigmoid(
        (
            chroma_residual
            - settings["detail_chroma_saturation_threshold"]
            * settings["chroma_fringe_threshold_scale"]
        )
        * settings["chroma_fringe_slope"]
    )

    dark_protect = torch.sigmoid(
        (luma - settings["detail_chroma_dark_protect"])
        * settings["chroma_dark_protect_slope"]
    )

    mask = (edge_mask * chroma_mask * fringe_mask * dark_protect).clamp(0.0, 1.0)

    chroma_delta = chroma_delta.clamp(
        -settings["detail_chroma_cleanup_limit"],
        settings["detail_chroma_cleanup_limit"],
    )

    clean_chroma = chroma + chroma_delta * mask * strength
    out = luma + clean_chroma

    # keep luma stable after chroma cleanup
    luma_error = rgb_luma(out) - luma
    out = out - luma_error

    return torch.clamp(out, 0.0, 1.0)


def subpixel_edge_reconstruction(
    image: torch.Tensor,
    net: Optional[DLAANet],
    motion_gate: float,
    strength: float,
    features: Optional[ImageFeatures] = None,
    grid_cache: Optional[dict] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    sample_scale = float(settings["detail_subpixel_sample_scale"])
    if sample_scale == 0.0:
        return image

    _, edge, sx, sy = image_features(image, net, features).luma_edge(
        return_grad=True
    )

    edge_mask = torch.sigmoid(
        (edge - settings["detail_subpixel_edge_threshold"])
        * settings["detail_subpixel_edge_slope"]
    )

    B, C, H, W = image.shape

    nx = sx / edge.clamp(min=1e-6)
    ny = sy / edge.clamp(min=1e-6)

    offset_x = nx.squeeze(1) * sample_scale * (2.0 / W)
    offset_y = ny.squeeze(1) * sample_scale * (2.0 / H)

    base_grid = pixel_grid(image, grid_cache)

    offset = torch.stack((offset_x, offset_y), dim=-1)

    grid_pos = base_grid + offset
    grid_neg = base_grid - offset

    sample_pos = F.grid_sample(
        image,
        grid_pos,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )

    sample_neg = F.grid_sample(
        image,
        grid_neg,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )

    reconstructed = (sample_pos + sample_neg) * 0.5

    delta = reconstructed - image
    delta = delta.clamp(
        -settings["detail_subpixel_delta_limit"],
        settings["detail_subpixel_delta_limit"],
    )

    stable_motion = 1.0 - min(
        max(
            float(motion_gate) * settings["detail_subpixel_motion_protect"],
            0.0,
        ),
        1.0,
    )

    blend = (edge_mask * strength * stable_motion).clamp(
        0.0,
        settings["detail_subpixel_blend_limit"],
    )

    out = image + delta * blend

    return torch.clamp(out, 0.0, 1.0)


def temporal_specular_stabilizer(
    image: torch.Tensor,
    previous: Optional[torch.Tensor],
    motion_gate: float,
    strength: float,
    net: Optional[DLAANet] = None,
    features: Optional[ImageFeatures] = None,
    previous_features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    if previous is None or previous.shape != image.shape:
        return image

    features = image_features(image, net, features)
    luma = features.luma()
    previous_features = image_features(previous, net, previous_features)
    prev_luma = previous_features.luma()

    local_avg = features.blur(3)

    prev_local_avg = previous_features.blur(3)

    current_spec = (image - local_avg).clamp(min=0.0)
    previous_spec = (previous - prev_local_avg).clamp(min=0.0)

    spec_energy = rgb_luma(current_spec)

    bright_mask = torch.sigmoid(
        (luma - settings["detail_specular_temporal_threshold"])
        * settings["detail_specular_temporal_slope"]
    )

    spec_mask = torch.sigmoid(
        (spec_energy - settings["detail_specular_temporal_detail_threshold"])
        * settings["temporal_spec_detail_slope"]
    )

    # avoid pulling moving highlights from history
    local_motion = torch.abs(luma - prev_luma)
    local_stable = 1.0 - torch.clamp(
        local_motion / settings["temporal_spec_motion_scale"],
        0.0,
        1.0,
    )

    global_stable = 1.0 - min(
        max(
            float(motion_gate)
            * settings["detail_specular_temporal_motion_protect"],
            0.0,
        ),
        1.0,
    )

    blend = (
        bright_mask * spec_mask * local_stable * global_stable * strength
    ).clamp(0.0, settings["detail_specular_temporal_blend_limit"])

    stabilized_spec = torch.lerp(
        current_spec,
        previous_spec,
        blend,
    )

    delta = stabilized_spec - current_spec
    delta = delta.clamp(
        -settings["detail_specular_temporal_delta_limit"],
        settings["detail_specular_temporal_delta_limit"],
    )

    out = image + delta

    return torch.clamp(out, 0.0, 1.0)


def local_tone_mapping(
    image: torch.Tensor,
    highlight_mask: torch.Tensor,
    motion_gate: float,
    strength: float,
    net: Optional[DLAANet] = None,
    features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    radius = int(settings["detail_local_tonemap_radius"])
    radius = max(3, radius)

    if radius % 2 == 0:
        radius += 1

    luma = image_features(image, net, features).luma()
    local_avg = ImageFeatures(luma, net).blur(radius)

    local_contrast = luma - local_avg
    local_contrast = local_contrast.clamp(
        -settings["detail_local_tonemap_limit"],
        settings["detail_local_tonemap_limit"],
    )

    if highlight_mask is not None:
        highlight_protect = (
            1.0
            - highlight_mask
            * settings["detail_local_tonemap_highlight_protect"]
        )
    else:
        highlight_protect = (
            1.0
            - torch.sigmoid(
                (luma - settings["local_tonemap_highlight_luma"])
                * settings["local_tonemap_highlight_slope"]
            )
            * settings["detail_local_tonemap_highlight_protect"]
        )

    shadow_mask = torch.sigmoid(
        (settings["detail_local_tonemap_shadow_threshold"] - luma)
        * settings["local_tonemap_shadow_slope"]
    )

    shadow_lift = (
        shadow_mask
        * settings["detail_local_tonemap_shadow_lift"]
        * highlight_protect
    )

    motion_stable = 1.0 - min(
        max(
            float(motion_gate)
            * settings["detail_local_tonemap_motion_protect"],
            0.0,
        ),
        1.0,
    )

    luma_delta = (
        (local_contrast * highlight_protect + shadow_lift)
        * strength
        * motion_stable
    )

    luma_delta = luma_delta.clamp(
        -settings["detail_local_tonemap_limit"],
        settings["detail_local_tonemap_limit"],
    )

    # preserve RGB balance with a luma ratio
    target_luma = (luma + luma_delta).clamp(0.0, 1.0)

    ratio = target_luma / luma.clamp(min=1e-6)
    ratio = ratio.clamp(
        settings["local_tonemap_ratio_min"],
        settings["local_tonemap_ratio_max"],
    )
    out = image * ratio

    return torch.clamp(out, 0.0, 1.0)


def fur_hair_stabilizer(
    image: torch.Tensor,
    previous: Optional[torch.Tensor],
    net: Optional[DLAANet],
    motion_gate: float,
    strength: float,
    features: Optional[ImageFeatures] = None,
    previous_features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    strength = clamp01(strength)

    if strength == 0.0:
        return image

    if previous is None or previous.shape != image.shape:
        return image

    features = image_features(image, net, features)
    _, edge = features.luma_edge()

    local_avg = features.blur(3)
    prev_local_avg = image_features(previous, net, previous_features).blur(3)

    fine_detail = rgb_luma((image - local_avg).abs())
    prev_detail = previous - prev_local_avg
    current_detail = image - local_avg

    edge_mask = torch.sigmoid(
        (edge - settings["detail_fur_edge_threshold"])
        * settings["edge_aa_slope"]
    )

    detail_mask = torch.sigmoid(
        (fine_detail - settings["detail_fur_detail_threshold"])
        * settings["fur_detail_slope"]
    )

    stable_motion = 1.0 - min(
        max(float(motion_gate) * settings["detail_fur_motion_protect"], 0.0),
        1.0,
    )

    fur_mask = (edge_mask * detail_mask * stable_motion).clamp(0.0, 1.0)

    blend = (fur_mask * strength).clamp(
        0.0, settings["detail_fur_blend_limit"]
    )

    stabilized_detail = torch.lerp(
        current_detail,
        prev_detail,
        blend,
    )

    base = local_avg
    out = base + stabilized_detail

    return torch.clamp(out, 0.0, 1.0)


def stabilize_fine_detail(
    current: torch.Tensor,
    previous: Optional[torch.Tensor],
    strength: float,
    motion_threshold: float,
    net: Optional[DLAANet] = None,
    features: Optional[ImageFeatures] = None,
    previous_features: Optional[ImageFeatures] = None,
    *,
    settings: Mapping[str, float | int | bool],
) -> torch.Tensor:
    if previous is None:
        return current

    if previous.shape != current.shape:
        return current

    strength = clamp01(strength)

    if strength == 0.0:
        return current

    current_base = image_features(current, net, features).blur(3)
    previous_base = image_features(previous, net, previous_features).blur(3)

    current_detail = current - current_base
    previous_detail = previous - previous_base

    current_base_luma = rgb_luma(current_base)
    previous_base_luma = rgb_luma(previous_base)

    base_motion = torch.abs(current_base_luma - previous_base_luma)
    stable_area = 1.0 - torch.clamp(
        base_motion / motion_threshold,
        0.0,
        1.0,
    )

    detail_energy = rgb_luma(current_detail.abs())

    line_mask = torch.sigmoid(
        (detail_energy - settings["detail_shimmer_threshold"])
        * settings["detail_shimmer_slope"]
    )

    blend_mask = (line_mask * stable_area * strength).clamp(
        0.0,
        settings["detail_shimmer_max_blend"],
    )

    stabilized_detail = torch.lerp(
        current_detail,
        previous_detail,
        blend_mask,
    )

    return torch.clamp(current_base + stabilized_detail, 0.0, 1.0)
