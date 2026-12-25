# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""凤希AI - 多行提示词（行式素材 + 提示词编辑器）

每行前面可点选参考图（复用场景管理器的素材选择器），后面是提示词文本。
不带任何左侧输入端口，整份列表输出给「提示词加载器」按索引取用，编辑与取用分离。
"""

import datetime

from fxai_prompt_list_utils import preview_text, parse_prompt_rows


class FxAiPromptList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 前端隐藏字段：由 js/fxai_prompt_list.js 写入 JSON 数组
                "lines_data": ("STRING", {"default": "[]", "multiline": False}),
            },
        }

    RETURN_TYPES = ("LIST", "INT", "LIST")
    RETURN_NAMES = ("提示词列表", "总行数", "参考图路径列表")
    FUNCTION = "execute"
    CATEGORY = "凤希AI/提示词"

    def execute(self, lines_data="[]"):
        rows = parse_prompt_rows(lines_data)
        lines = [text for text, _ in rows]
        ref_images = [images for _, images in rows]
        total = len(lines)
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if total == 0:
            print(f"[凤希AI] {now} 多行提示词：清单还是空的，请先在节点里写上提示词")
        else:
            with_img = sum(1 for images in ref_images if images.strip())
            print(f"[凤希AI] {now} 多行提示词：已载入 {total} 条，其中 {with_img} 条配有参考图；第 1 条：{preview_text(lines[0])}")
        return (lines, total, ref_images)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # 界面里改字不一定能反映到缓存哈希，强制每次都重新执行
        return float("nan")
