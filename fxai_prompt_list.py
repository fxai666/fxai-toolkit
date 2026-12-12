# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""凤希AI - 多行提示词（纯列表编辑器）

只有一个界面列表，不带任何左侧输入端口，输出整份提示词列表。
按索引取用的动作交给「提示词加载器」完成，编辑与取用分离。
"""

import datetime

from fxai_prompt_list_utils import preview_text, parse_prompt_list


class FxAiPromptList:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 前端隐藏字段：由 js/fxai_prompt_list.js 写入 JSON 数组
                "lines_data": ("STRING", {"default": "[]", "multiline": False}),
            },
        }

    RETURN_TYPES = ("LIST", "INT")
    RETURN_NAMES = ("提示词列表", "总行数")
    FUNCTION = "execute"
    CATEGORY = "凤希AI/提示词"

    def execute(self, lines_data="[]"):
        lines = parse_prompt_list(lines_data)
        total = len(lines)
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if total == 0:
            print(f"✅ [凤希AI] {now} 提示词清单还是空的，请先在节点里写上提示词")
        else:
            print(f"✅ [凤希AI] {now} 提示词清单已载入，一共 {total} 条。第 1 条：{preview_text(lines[0])}")
        return (lines, total)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # 界面里改字不一定能反映到缓存哈希，强制每次都重新执行
        return float("nan")
