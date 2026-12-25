# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 通用图片保存 V1：单张/批量图片 → fxai/image/<目录>/，不绑任何模型。
# 与视频保存 V1（FxAiVideoSaveV1）成对：
#   - 视频保存：帧序列 → mp4，接循环的 ForLoopStart.index 当「视频序号」，每轮存 <序号>.mp4
#   - 图片保存：IMAGE → png，接循环的 ForLoopStart.index 当「图片序号」，每轮存 <序号>.png
#
# 命名与产物登记口径与视频保存一致：
#   - 图片序号 < 0：时间戳命名，save_result 登记（整批一次性产出，走下载令牌）
#   - 图片序号 >= 0：固定序号命名 <序号>.png，broadcast scene_saved 过程广播
#     （循环场景：每轮序号不同 → 各自独立落盘，绝不互相覆盖）
# IS_CHANGED 恒返回 nan，保证循环里每轮都重新执行落盘，不吃执行缓存。

import os
import gc
from datetime import datetime

import numpy as np
import torch
from PIL import Image

import folder_paths
import fxai_task_store
from fxai_image_manager_v2 import safe_path_join, get_image_dir


def _to_int_index(value):
    """把「图片序号」统一规范成 int。

    条件选择等逻辑节点的默认值是文本输入框，可能传出 "0" / "-1" 这类数字字符串；
    空串或非数字回退 -1（时间戳命名），避免和 0 比较时抛 TypeError。
    """
    if value is None:
        return -1
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return -1
        try:
            return int(float(text))
        except ValueError:
            print("[凤希AI] 图片保存：序号「%s」不是整数，已按时间戳命名" % text)
            return -1
    print("[凤希AI] 图片保存：序号类型不支持（%s），已按时间戳命名" % type(value).__name__)
    return -1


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
                "图片名称": ("INT", {"default": -1, "min": -1,
                                 "tooltip": "填数字序号：-1=时间戳命名，>=0=存为 000.png 等；也接受数字字符串（如条件选择传来的 \"0\"）。"}),
                "目录": ("STRING", {"default": "sucai"}),
            },
        }

    def run(self, 图片, 图片名称=-1, 目录="sucai"):
        if 图片 is None:
            return (图片, "", "")

        图片名称 = _to_int_index(图片名称)
        save_subdir = (目录 or "sucai").strip() or "sucai"
        target_dir = get_image_dir(save_subdir)

        if 图片名称 < 0:
            filename = "fxai_%s.png" % datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        else:
            filename = "%03d.png" % 图片名称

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
            release_after_save(index=图片名称)
        except Exception as e:
            print("[凤希AI] 自动清理缓存失败（不影响落盘）：%s: %s" % (type(e).__name__, e))

        if saved:
            try:
                # 每轮都登记结果：单图（循环 1 轮）→ /fxai/tasks/result 能拿到下载令牌；
                # 循环多轮 → 每轮文件名不同、目录里齐全，令牌随轮次更新不影响按目录取全量。
                fxai_task_store.save_result("image", save_subdir, saved)
                if 图片名称 >= 0:
                    fxai_task_store.broadcast("scene_saved", {
                        "scene_index": 图片名称,
                        "scene_count": 图片名称 + 1,
                        "path": save_path,
                        "message": "第 %d 张图片已保存" % (图片名称 + 1),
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
