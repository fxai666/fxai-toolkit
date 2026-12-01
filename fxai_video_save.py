# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 通用视频保存 V1：帧序列 → mp4，不绑任何模型。
# 修脸、补帧、超分这类「帧原样走一遍」的流程用它，不占 MiniMax 那套的口径。
#
# 与 MiniMax 视频保存 V2 的差别只有音频可选：没接就出无声视频，不再因为缺音轨卡住。
# 帧率默认 24，可直接接拆帧节点的帧率输出；编码与入库复用 V2 的 save_video，
# 不复制第二份 ffmpeg 代码。

import gc
import os

import torch

import fxai_task_store
from fxai_minimax_video_save_v2 import get_video_dir, save_video


class FxAiVideoSaveV1:
    CATEGORY = "凤希AI/视频"
    FUNCTION = "run"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("过渡帧", "视频文件路径", "保存目录")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片序列": ("IMAGE",),
                "视频序号": ("INT", {"default": -1, "min": -1}),
                "保存目录": ("STRING", {"default": "sucai"}),
                "帧率FPS": ("INT", {"default": 24, "min": 1, "max": 240, "step": 1}),
            },
            "optional": {
                "音频": ("AUDIO",),
                # 追加在最后：老工作流的 widgets_values 只有 3 个值，
                # 第 4 个会取默认值 True，不会错位。
                "保存后释放": ("BOOLEAN", {
                    "default": True,
                    "label_on": "释放",
                    "label_off": "不释放",
                    "tooltip": "保存完这一段就把模型和显存/内存全部放掉，再进下一轮循环。\n"
                               "开着：每段峰值只占一份权重（约 35G），不会越跑越高。\n"
                               "关掉：模型留在显存里跨段复用，单段更快，但内存会累积。",
                }),
                "完整清理间隔": ("INT", {
                    "default": 5, "min": 0, "max": 100, "step": 1,
                    "tooltip": "每隔几段做一次完整清理（多轮 gc + malloc_trim 把空闲堆还给系统）。\n"
                               "默认 5：第 5、10、15…段过后清一次，防止跑久了内存顶到容器上限被 OOM。\n"
                               "0 = 关闭，只做每段的普通释放。",
                }),
            },
        }

    def run(self, 图片序列, 视频序号=-1, 保存目录="sucai", 帧率FPS=24, 音频=None,
            保存后释放=True, 完整清理间隔=5):
        if 图片序列 is None:
            return (图片序列, "", "")

        save_subdir = (保存目录 or "sucai").strip() or "sucai"
        target_dir = get_video_dir(save_subdir)

        过渡帧 = 图片序列[-1:]

        video_path = save_video(
            images=图片序列,
            save_dir=target_dir,
            audio=音频,
            fps=帧率FPS,
            custom_num=视频序号,
        )

        del 图片序列
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 本段存完就把这一轮占的模型/显存/内存全放掉，再进下一个循环。
        # 只 del + empty_cache 是不够的：权重还 staged 在 pinned 内存里
        # （实测一段 32.4G），循环 20 段就会叠成两份甚至三份。
        #
        # shrink_working_set 必须关掉！`SetProcessWorkingSetSize(-1,-1)` 会把进程
        # 的工作集强行换出到页面文件，下一段再 stage 32.4G 时要从页面文件读回来 ——
        # 实测「模型初始化」从 1 分 15 秒涨到 28 分 51 秒（2026-10-31 01:25）。
        # 清显存 + 卸模型本身是快的，慢的是这个强制换出。
        段号 = 视频序号 + 1 if 视频序号 >= 0 else 1
        # 每 N 段兜底一次完整清理。普通释放只卸模型、清显存，glibc 的空闲堆还在
        # 进程里，RSS 会一段涨 6~8G，十几段就顶穿容器内存被内核 OOM 整容器杀掉
        # （2026-12-01 超分第 8 段，56G 上限，日志停在 decode 第 1 帧，无任何 traceback）。
        是否完整清理 = bool(
            完整清理间隔 and 完整清理间隔 > 0
            and 视频序号 >= 0 and 段号 % 完整清理间隔 == 0
        )

        if 保存后释放 or 是否完整清理:
            try:
                from fxai_release_resources import release_resources
                info = release_resources(unload_models=True, empty_cuda=True,
                                         shrink_working_set=False,
                                         deep=是否完整清理)
                if 是否完整清理:
                    if info and info.get("rss_before") is not None:
                        print(f"[凤希AI] 第 {段号} 段已保存｜完整清理：常驻 "
                              f"{info['rss_before']:.1f}G → {info['rss_after']:.1f}G"
                              f"（归还 {info['rss_before'] - info['rss_after']:.1f}G，"
                              f"trim={'ok' if info.get('trimmed') else 'n/a'}，"
                              f"耗时 {info.get('elapsed', 0):.1f}s）")
                    else:
                        print(f"[凤希AI] 第 {段号} 段已保存｜完整清理完成")
                else:
                    print(f"[凤希AI] 第 {段号} 段已保存，显存与内存已释放")
            except Exception as e:
                print(f"[凤希AI] 保存后释放失败（不影响成片）：{type(e).__name__}: {e}")

        if video_path and os.path.exists(video_path):
            try:
                if 视频序号 < 0:
                    fxai_task_store.save_result("video", save_subdir,
                                                [os.path.basename(video_path)])
                else:
                    fxai_task_store.broadcast("scene_saved", {
                        "scene_index": 视频序号,
                        "scene_count": 视频序号 + 1,
                        "path": video_path,
                        "message": f"第 {视频序号 + 1} 个场景视频已生成",
                    })
            except Exception as e:
                print(f"[凤希AI] 视频广播失败：{e}")

        return (过渡帧, video_path, target_dir)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
