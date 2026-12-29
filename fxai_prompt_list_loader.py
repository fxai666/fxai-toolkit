# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""凤希AI - 提示词加载器

按索引从「多行提示词」输出的列表里取一条，并可拼接通用提示词 / 尾部通用提示词；
同时按同一索引取出该行在提示词列表里配的参考图路径，直接加载成 IMAGE 输出。
不带自己的列表界面，专门给循环链路用。
"""

import datetime
import os

from fxai_character_image_selector import get_image_path
from fxai_image_utils import load_single_image
from fxai_prompt_list_utils import join_prompt, parse_prompt_list
from fxai_task_store import broadcast


def _pick_ref_path(ref_images, idx):
    """按索引取对应行的参考图路径串（逗号分隔），越界回卷，空行返回空串。"""
    if not isinstance(ref_images, (list, tuple)) or len(ref_images) == 0:
        return ""
    item = ref_images[idx % len(ref_images)]
    if isinstance(item, (list, tuple)):
        return ",".join(str(x).strip() for x in item if str(x or "").strip())
    return "" if item is None else str(item).strip()


def _load_ref_images(path_str):
    """把逗号分隔的 subdir/filename 路径串加载成 IMAGE 批次；无图/缺图返回 None 不中断循环。"""
    if not path_str:
        return None
    images = []
    for rel_path in [p.strip() for p in path_str.split(",") if p.strip()]:
        try:
            full_path = get_image_path(rel_path)
        except ValueError as e:
            print(f"[凤希AI] 提示词加载器：{e}（{rel_path}）")
            continue
        if not os.path.isfile(full_path):
            print(f"[凤希AI] 提示词加载器：参考图不存在，跳过 {full_path}")
            continue
        try:
            images.append(load_single_image(full_path))
        except Exception as e:
            print(f"[凤希AI] 提示词加载器：参考图加载失败 {full_path} → {e}")
    return images if images else None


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
                "参考图路径列表": ("LIST", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "INT", "IMAGE")
    RETURN_NAMES = ("提示词", "行索引", "总行数", "参考图")
    FUNCTION = "load_prompt"
    CATEGORY = "凤希AI/提示词"

    def load_prompt(self, 提示词列表, 当前索引, 通用提示词="", 尾部通用提示词="", 提示词用法="替换", 参考图路径列表=None):
        lines = parse_prompt_list(提示词列表)
        total = len(lines)
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if total == 0:
            message = "采用通用提示词"
            print(f"[凤希AI] {now} 提示词加载器：{message}")
            broadcast("scene_executing", {"current": 0, "total": 0, "message": message})
            return (join_prompt(通用提示词, "", 尾部通用提示词), 0, 0, None)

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
        ref_images = _load_ref_images(_pick_ref_path(参考图路径列表, idx))

        message = (f"第 {idx + 1} 条采用通用提示词" if not body
                   else f"第 {idx + 1} 条采用自定义提示词")
        print(f"[凤希AI] {now} 提示词加载器：{message}")
        # 只带给人看的一句话，不把整段提示词塞进广播，免得客户端界面被长文本撑满
        broadcast("scene_executing", {
            "current": idx + 1,
            "total": total,
            "index": idx,
            "message": message,
        })
        return (prompt, idx, total, ref_images)
