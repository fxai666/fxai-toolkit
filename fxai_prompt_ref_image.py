# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""凤希AI - 提示词参考图加载

把「提示词加载器」按当前行取出的参考图路径串（逗号分隔的 subdir/filename）
加载成 IMAGE 批次，供图片编辑节点使用。某行未选图时安静返回空，不中断循环。
"""

import os

from fxai_character_image_selector import get_image_path
from fxai_image_utils import load_single_image


class FxAiPromptRefImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                "图片路径": ("STRING", {"default": "", "multiline": False, "forceInput": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("图片列表", "总数量")
    FUNCTION = "load_images"
    CATEGORY = "凤希AI/提示词"

    def load_images(self, 图片路径=""):
        path_str = "" if 图片路径 is None else str(图片路径).strip()
        if not path_str:
            return (None, 0)

        images = []
        for rel_path in [p.strip() for p in path_str.split(",") if p.strip()]:
            try:
                full_path = get_image_path(rel_path)
            except ValueError as e:
                print(f"[凤希AI] 提示词参考图：{e}（{rel_path}）")
                continue
            if not os.path.isfile(full_path):
                print(f"[凤希AI] 提示词参考图：文件不存在，跳过 {full_path}")
                continue
            try:
                images.append(load_single_image(full_path))
            except Exception as e:
                print(f"[凤希AI] 提示词参考图：加载失败 {full_path} → {e}")

        if not images:
            return (None, 0)
        return (images, len(images))

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
