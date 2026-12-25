# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 通用图片保存 V1：单张/批量图片 → fxai/image/<目录>/，不绑任何模型。
# 与视频保存 V1（FxAiVideoSaveV1）成对：
#   - 视频保存：帧序列 → mp4，接循环的 ForLoopStart.index 当「视频序号」，每轮存 <序号>.mp4
#   - 图片保存：IMAGE → png，「图片名称」可填任意文字文件名，或接循环索引存 <序号>.png
#
# 命名口径：
#   - 空 / "-1" / 负数 → 时间戳命名 fxai_*.png，save_result 登记（整批一次性产出，走下载令牌）
#   - 非负整数（如 0、7、"0"、"7"）→ 固定序号命名 <序号>.png，broadcast scene_saved 过程广播
#     （循环场景：每轮序号不同 → 各自独立落盘，绝不互相覆盖）
#   - 其他文字（如 "角色A"、"角色A.png"）→ 清洗非法字符后自动补 .png，按自定义文件名落盘
# IS_CHANGED 恒返回 nan，保证循环里每轮都重新执行落盘，不吃执行缓存。

import os
import gc
import re
from datetime import datetime

import numpy as np
import torch
from PIL import Image

import folder_paths
import fxai_task_store
from fxai_image_manager_v2 import safe_path_join, get_image_dir


def _resolve_image_name(value):
    """把「图片名称」解析成 (filename, index)。

    - 空 / 负数 / "-1" → (None, None)：时间戳命名
    - 非负整数（含 INT 连线与数字字符串）→ ("%03d.png" % idx, idx)：保留序号语义
    - 其他文本 → (清洗后的文件名 + ".png", None)：自定义文件名
    """
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, (int, float)):
        idx = int(value)
        return (None, None) if idx < 0 else ("%03d.png" % idx, idx)

    text = "" if value is None else str(value).strip()
    if not text:
        return None, None
    if re.fullmatch(r"[+-]?\d+", text):
        idx = int(text)
        return (None, None) if idx < 0 else ("%03d.png" % idx, idx)

    # 自定义文件名：挡掉路径分隔符与 Windows 非法字符，统一补 .png
    name = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", text).strip().strip(".")
    if name.lower().endswith(".png"):
        name = name[:-4].strip().strip(".")
    if not name:
        print("[凤希AI] 图片保存：文件名「%s」不含有效字符，已按时间戳命名" % text)
        return None, None
    return name + ".png", None


class FxAiImageSaveV1:
    CATEGORY = "凤希AI/图片"
    FUNCTION = "run"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("图片", "图片文件路径", "目录")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片": ("IMAGE",),
                "图片名称": ("STRING", {"default": "-1",
                                  "tooltip": "可填任意文字文件名（如 角色A、角色A.png，自动补 .png）；填 -1 或留空=时间戳命名；填 0/1/7 等数字=存为 000.png/001.png/007.png。接 INT 连线会自动转字符串，兼容原有循环索引。"}),
                "目录": ("STRING", {"default": "sucai"}),
            },
        }

    def run(self, 图片, 图片名称="-1", 目录="sucai"):
        if 图片 is None:
            return (图片, "", "")

        filename, index = _resolve_image_name(图片名称)
        save_subdir = (目录 or "sucai").strip() or "sucai"
        target_dir = get_image_dir(save_subdir)

        if filename is None:
            filename = "fxai_%s.png" % datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        save_path = safe_path_join(target_dir, filename)
        if save_path is None:
            print("[凤希AI] 图片保存路径安全校验失败，禁止写入：%s" % filename)
            return (图片, "", target_dir)

        img_np = (图片.cpu().numpy() * 255).astype(np.uint8)
        saved = []
        try:
            for i in range(img_np.shape[0]):
                if img_np.shape[0] == 1:
                    fp = save_path
                else:
                    base, ext = os.path.splitext(save_path)
                    fp = "%s_%03d%s" % (base, i, ext)
                Image.fromarray(img_np[i]).save(fp)
                saved.append(os.path.basename(fp))
        except Exception as e:
            print("[凤希AI] 图片保存失败：%s" % e)
            return (图片, "", target_dir)

        # 存完顺手清执行缓存 + 显存池，模型权重不碰、跨轮复用。
        try:
            from fxai_release_resources import release_after_save
            release_after_save(index=index if index is not None else -1)
        except Exception as e:
            print("[凤希AI] 自动清理缓存失败（不影响落盘）：%s: %s" % (type(e).__name__, e))

        if saved:
            try:
                # 每轮都登记结果：单图（循环 1 轮）→ /fxai/tasks/result 能拿到下载令牌；
                # 循环多轮 → 每轮文件名不同、目录里齐全，令牌随轮次更新不影响按目录取全量。
                fxai_task_store.save_result("image", save_subdir, saved)
                if index is not None:
                    fxai_task_store.broadcast("scene_saved", {
                        "scene_index": index,
                        "scene_count": index + 1,
                        "path": save_path,
                        "message": "第 %d 张图片已保存" % (index + 1),
                    })
            except Exception as e:
                print("[凤希AI] 图片广播失败：%s" % e)

        del img_np
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[凤希AI] 图片成功保存：%s" % save_path)
        return (图片, save_path, target_dir)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
