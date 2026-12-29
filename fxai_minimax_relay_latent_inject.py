# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""双采二采续接注入：在 latent 放大后把续接帧重新编码写回 AV latent 前缀。

一采 V2 注入的 AV latent 前缀经过超分网络会被改写、noise_mask 也会丢失，
因此二采前按放大后的潜变量尺寸重新编码续接帧并重建 noise_mask。
续接文件与编码规则复用 fxai_scene_relay / fxai_minimax_image_to_video_v2，不另立口径。
"""

import torch
import comfy.nested_tensor
from fxai_minimax_image_to_video_v2 import _relay_payload_to_av_latent


class FxAiMiniMaxRelayLatentInject:
    """MiniMax 二采续接注入：放大后重建 AV latent 前缀与 noise_mask。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "AV潜变量": ("LATENT",),
                "视频VAE": ("VAE",),
                "续接段序号": ("INT", {"default": 0, "min": -1, "max": 9999, "step": 1,
                                  "tooltip": "与图生视频V2同一口径：第2段填1，读 001.pt"}),
                "续接重绘强度": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "与图生视频V2同一口径：小于1时按该强度写二采前缀，等于1跳过"}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("AV潜变量",)
    FUNCTION = "run"
    CATEGORY = "凤希AI/MiniMax"

    def run(self, AV潜变量, 视频VAE, 续接段序号, 续接重绘强度):
        prefix_redraw = max(0.0, min(1.0, float(续接重绘强度)))
        if prefix_redraw >= 1.0:
            return (AV潜变量,)

        from fxai_scene_relay import load_relay_payload
        payload = load_relay_payload(int(续接段序号))
        if payload is None:
            return (AV潜变量,)

        frames = payload.get("frames")
        if frames is None or int(frames.shape[0]) == 0:
            return (AV潜变量,)

        samples = AV潜变量["samples"]
        if getattr(samples, "is_nested", False):
            video, audio = samples.unbind()
        else:
            video, audio = samples, None
        if video.ndim != 5:
            return (AV潜变量,)

        rv, _ = _relay_payload_to_av_latent(payload, 视频VAE, None, video, audio)
        if (rv is None or rv.shape[0] != video.shape[0] or rv.shape[1] != video.shape[1]
                or rv.shape[3] != video.shape[3] or rv.shape[4] != video.shape[4]
                or rv.shape[2] < 1 or rv.shape[2] > video.shape[2]):
            return (AV潜变量,)

        video = video.clone()
        video[:, :, :rv.shape[2], :, :] = rv.to(device=video.device, dtype=video.dtype)
        video_mask = torch.ones_like(video)
        video_mask[:, :, :rv.shape[2], :, :] = prefix_redraw

        out = dict(AV潜变量)
        masks = AV潜变量.get("noise_mask")
        if audio is None:
            out["samples"] = video
            out["noise_mask"] = video_mask
        else:
            if masks is not None and getattr(masks, "is_nested", False):
                audio_mask = tuple(masks.unbind())[1].clone()
            else:
                audio_mask = torch.ones_like(audio)
            out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
            out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))

        print("[凤希AI] 第 %d 段二采续接已注入" % (int(续接段序号) + 1))
        return (out,)
