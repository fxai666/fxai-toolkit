# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""凤希AI - 多行提示词 - 指定序号取用

列表里每一行的「序号」可以自己写，默认 1、2、3…（1 基，符合直觉）。
取值时按「当前索引 + 1」精确匹配序号，不按行顺序：
  当前索引 0 → 序号 1，当前索引 2 → 序号 3。
匹配上就返回那一行的提示词；匹配不上返回 通用提示词 + 尾部通用提示词。
适合一个清单里只有零星几条要单独给词的场景（比如只给 3、5、7 号单独写）。
"""

import datetime

from fxai_prompt_list_utils import join_prompt, parse_keyed_list, preview_text
from fxai_task_store import broadcast


class FxAiMultiLinePromptMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 前端隐藏字段：由 js/fxai_multiline_prompt_map.js 写入 [[序号, 文本], ...]
                "lines_data": ("STRING", {"default": "[]", "multiline": False}),
                # 可连线，也可直接手填序号（0 基：0 对应界面上的序号 1）
                "当前索引": ("INT", {"default": 0, "min": 0}),
            },
            "optional": {
                "通用提示词": ("STRING", {"default": "", "forceInput": True}),
                "尾部通用提示词": ("STRING", {"default": "", "forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("提示词", "是否命中")
    FUNCTION = "execute"
    CATEGORY = "凤希AI/提示词"

    def execute(self, lines_data="[]", 当前索引=0, 通用提示词="", 尾部通用提示词=""):
        items = parse_keyed_list(lines_data)
        idx = int(当前索引)
        # 界面序号是 1 基，索引是 0 基，匹配时补 1
        target_no = idx + 1
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for no, text in items:
            if no == target_no:
                message = f"第 {target_no} 条有单独写的提示词，这次就用它：{preview_text(text)}"
                print(f"✅ [凤希AI] {now} {message}")
                broadcast("scene_executing", {
                    "current": target_no,
                    "total": len(items),
                    "index": idx,
                    "hit": True,
                    "message": message,
                })
                return (join_prompt(通用提示词, text, 尾部通用提示词), True)

        keys = [str(n) for n, _ in items]
        shown = "、".join(keys[:15]) + (f" 等 {len(keys)} 条" if len(keys) > 15 else "")
        message = (f"第 {target_no} 条没有单独写提示词，这次用通用的"
                   f"（清单里单独写了：{shown or '无'}）")
        print(f"✅ [凤希AI] {now} {message}")
        broadcast("scene_executing", {
            "current": target_no,
            "total": len(items),
            "index": idx,
            "hit": False,
            "message": message,
        })
        return (join_prompt(通用提示词, "", 尾部通用提示词), False)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
