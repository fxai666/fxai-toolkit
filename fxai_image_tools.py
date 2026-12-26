# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""凤希AI 图像工具节点（缩放 / 拼接，从 fxai_loop.py 按职责拆出）。"""

import torch
from PIL import Image

from fxai_image_utils import pil_to_tensor, tensor_to_pil

# ---------------------------------------------------------------------------
# 图像
# ---------------------------------------------------------------------------
# 张量 ↔ PIL 用包里 fxai_image_utils 的共用实现，本文件直接复用。
from fxai_image_utils import pil_to_tensor, tensor_to_pil


class FxAiImageScaleDown:
    """把整批图缩放到指定宽高。

    crop=center 时先按目标比例居中裁掉多余部分再缩，不会压扁；
    crop=disabled 直接缩放，比例会变。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "width": ("INT", {"default": 512, "min": 1, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 512, "min": 1, "max": 16384, "step": 1}),
                "crop": (["disabled", "center"], {
                    "default": "disabled",
                    "tooltip": "center = 先按目标比例居中裁切再缩放，不改变画面比例。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "scale_down"
    CATEGORY = "凤希AI/图像"

    def scale_down(self, images, width, height, crop):
        src = images
        if crop == "center":
            old_w, old_h = images.shape[2], images.shape[1]
            old_aspect, new_aspect = old_w / old_h, width / height
            x = y = 0
            if old_aspect > new_aspect:
                x = round((old_w - old_w * (new_aspect / old_aspect)) / 2)
            elif old_aspect < new_aspect:
                y = round((old_h - old_h * (old_aspect / new_aspect)) / 2)
            src = images[:, y:old_h - y, x:old_w - x, :]

        out = [pil_to_tensor(tensor_to_pil(im).convert("RGB").resize((width, height), Image.LANCZOS))
               for im in src]
        return (torch.cat(out, dim=0),)


class FxAiImageConcat:
    """两张图拼一起。方向 right/down/left/up。

    match_image_size=True 时把 image2 等比缩到与 image1 同高（左右拼）或同宽（上下拼），
    否则两张尺寸不一致会直接报错。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "direction": (["right", "down", "left", "up"], {"default": "right"}),
                "match_image_size": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "两张图尺寸不同时必须开：把 image2 等比缩到与 image1 同高/同宽后再拼。",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "concat"
    CATEGORY = "凤希AI/图像"

    def concat(self, image1, image2, direction, match_image_size):
        if image1 is None:
            return (image2,)
        if image2 is None:
            return (image1,)

        horizontal = direction in ("right", "left")
        if match_image_size:
            # 逐张按比例缩到与 image1 同高（左右拼）或同宽（上下拼），不补边也不裁 ——
            # 比例本身没变，等比缩完尺寸就刚好吻合，补边反而会多出黑条。
            target_h = image1.shape[1]
            target_w = image1.shape[2]
            scaled = []
            for im in image2:
                pil = tensor_to_pil(im).convert("RGB")
                if horizontal:
                    size = (max(1, round(pil.width / pil.height * target_h)), target_h)
                else:
                    size = (target_w, max(1, round(pil.height / pil.width * target_w)))
                scaled.append(pil_to_tensor(pil.resize(size, Image.LANCZOS)))
            image2 = torch.cat(scaled, dim=0)

        # 批大小对齐：少的那批循环补齐，免得 cat 直接炸
        b1, b2 = image1.shape[0], image2.shape[0]
        if b1 != b2:
            n = max(b1, b2)
            if b1 != n:
                image1 = image1.repeat((n + b1 - 1) // b1, 1, 1, 1)[:n]
            if b2 != n:
                image2 = image2.repeat((n + b2 - 1) // b2, 1, 1, 1)[:n]

        if horizontal and image1.shape[1] != image2.shape[1]:
            raise ValueError(
                f"[凤希AI] 图片拼接：两张图高度不一致（{image1.shape[1]} vs {image2.shape[1]}），"
                "请把「匹配图片尺寸」打开")
        if not horizontal and image1.shape[2] != image2.shape[2]:
            raise ValueError(
                f"[凤希AI] 图片拼接：两张图宽度不一致（{image1.shape[2]} vs {image2.shape[2]}），"
                "请把「匹配图片尺寸」打开")

        if direction == "right":
            row = torch.cat((image1, image2), dim=2)
        elif direction == "down":
            row = torch.cat((image1, image2), dim=1)
        elif direction == "left":
            row = torch.cat((image2, image1), dim=2)
        else:
            row = torch.cat((image2, image1), dim=1)
        return (row,)
