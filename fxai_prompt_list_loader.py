# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""凤希AI - 提示词加载器

按索引从「多行提示词」输出的列表里取一条，并可拼接通用提示词 / 尾部通用提示词。
纯函数节点，不带自己的列表界面，专门给循环链路用。
"""

import datetime

from fxai_prompt_list_utils import join_prompt, parse_prompt_list, preview_text
from fxai_task_store import broadcast


class FxAiPromptListLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "提示词列表": ("LIST", {"forceInput": True}),
                "当前索引": ("INT", {"forceInput": True}),
            },
            "optional": {
                "通用提示词": ("STRING", {"default": "", "forceInput": True}),
                "尾部通用提示词": ("STRING", {"default": "", "forceInput": True}),
                # 当前行与通用提示词的组合方式；默认替换（顶掉通用词，保留尾部）
                "提示词用法": (["替换", "追加"], {
                    "default": "替换",
                    "tooltip": "替换=只用本行+尾部词（本行为空时仍用通用词）；追加=通用词+本行+尾部词",
                }),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("提示词", "行索引", "总行数")
    FUNCTION = "load_prompt"
    CATEGORY = "凤希AI/提示词"

    def load_prompt(self, 提示词列表, 当前索引, 通用提示词="", 尾部通用提示词="", 提示词用法="替换"):
        lines = parse_prompt_list(提示词列表)
        total = len(lines)
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if total == 0:
            message = "提示词清单是空的，这次只用通用提示词"
            print(f"✅ [凤希AI] {now} {message}")
            broadcast("scene_executing", {"current": 0, "total": 0, "message": message})
            return (join_prompt(通用提示词, "", 尾部通用提示词), 0, 0)

        # 索引越界/负数统一回卷，保证永远取到有效行
        idx = int(当前索引) % total
        body = lines[idx]
        if 提示词用法 == "追加":
            body_head = 通用提示词
        elif body:
            # 替换模式：当前行有内容才顶掉通用词
            body_head = ""
        else:
            # 当前行为空时不顶通用词，退回用它，避免结果只剩尾部
            body_head = 通用提示词
        prompt = join_prompt(body_head, body, 尾部通用提示词)

        message = f"正在使用第 {idx + 1}/{total} 条提示词：{preview_text(body)}"
        print(f"✅ [凤希AI] {now} {message}")
        # 只带给人看的一句话，不把整段提示词塞进广播，免得客户端界面被长文本撑满
        broadcast("scene_executing", {
            "current": idx + 1,
            "total": total,
            "index": idx,
            "message": message,
        })
        return (prompt, idx, total)
