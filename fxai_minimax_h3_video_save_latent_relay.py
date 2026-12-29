# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# MiniMax H3 专用视频保存（统一格式场景续接）：
# 场景续接按「视频序号+1」写 scene_relay/<视频序号+1:03d>.pt：末尾 5 帧 RGB 像素
# + 对应尾部音轨 + overlap_frames=5（原子节由各读端按需转成参考视频前 5 帧、
# 第 0 帧 K 帧锚或 AV latent 前缀，写端不再做 VAE 往返）。
# 落盘前按本段读到的 overlap_frames（即 5 帧）裁掉开头续接重叠帧（画面+音轨同步）。
# 视频编码复用 fxai_minimax_video_save_v2.save_video，V1/V2 代码保持原样。

import os
import re
import gc

import torch

import fxai_task_store
from fxai_minimax_video_save_v2 import save_video, get_video_dir


def _trim_audio_front(audio, frames, fps):
    """裁掉音轨开头 frames 帧对应的采样，与画面裁帧严格同步。

    取帧端（FxAiVideoSegmentLoad）按同一 fps、同一起点用 ffmpeg 抽画面和音频，
    所以这里裁掉 frames / fps 秒后，音轨起点正好落在保留的第一帧画面上。
    """
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return audio
    waveform = audio["waveform"]
    sr = int(audio.get("sample_rate") or 44100)
    samples = int(round(frames / float(fps) * sr))
    if samples <= 0 or waveform.shape[-1] <= samples:
        return audio
    return {"waveform": waveform[..., samples:], "sample_rate": sr}


class FxAiMiniMaxH3VideoSaveLatentRelay:
    CATEGORY = "凤希AI/MiniMax"
    FUNCTION = "run"

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("视频文件路径", "保存目录")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片序列": ("IMAGE",),
                "视频序号": ("INT", {"default": -1, "min": -1}),
                "音频": ("AUDIO",),
                "保存目录": ("STRING", {"default": "sucai"}),
            },
            "optional": {
                "AV潜变量": ("LATENT", {
                    "tooltip": "兼容旧连线入口：统一格式接点只存末尾 5 帧像素 + 音轨，\n"
                               "不再需要 AV 潜变量；需要 AV latent 前缀时由读端按需 VAE 编码。"}),
                "帧率FPS": ("INT", {"default": 24, "min": 1, "max": 240, "step": 1,
                                    "tooltip": "成片封装帧率。H3 采样默认 24fps；角色替换等 30fps 流需显式设为 30。"}),
                # 场景续接开关放最底部，与 V2 同口径：勾在「接缝的前一段」，按视频序号+1 写 PT 给下一段读
                "场景续接": ("BOOLEAN", {
                    "default": False,
                    "label_on": "续下一段", "label_off": "断开",
                    "tooltip": "勾上 = 本段末尾 5 帧像素 + 对应音轨写到 scene_relay/<视频序号+1:03d>.pt\n"
                               "（seg=视频序号+1），下一段按同号读，按需转成参考视频前 5 帧或 AV latent 前缀。\n"
                               "不勾 = 断开：删掉 <视频序号+1:03d>.pt（存在才删），下一段硬切。\n"
                               "接「影视剧场数据解析 / 场景加载器」的「场景续接」，按行跟着勾选走；\n"
                               "不接线 = 断开（默认不写续接接点）。\n"
                               "落盘时按接点里的 overlap_frames（5 帧）自动裁掉开头续接重叠帧（画面+音轨同步）。"}),
                "视频VAE": ("VAE", {
                    "tooltip": "兼容旧连线入口：统一格式接点直接存像素 + 音轨，写端不再做 VAE 编码；\n"
                               "读端需要 AV latent 前缀时才用图生视频 V2 自己的「视频VAE」编码。"}),
            },
        }

    def run(self, 图片序列, 视频序号, 音频, 保存目录="sucai", 场景续接=False,
            AV潜变量=None, 帧率FPS=24, 视频VAE=None):
        if 图片序列 is None:
            return ("", "")

        save_subdir = re.sub(r'[\\/*?:"<>|]', "", (保存目录 or "sucai").strip()) or "sucai"
        target_dir = get_video_dir(save_subdir)

        # 场景续接关闭：保存之前先删掉本段该留给下一段的接点 <视频序号+1:03d>.pt，
        # 再继续向下走。往下按接点里的 overlap_frames 决定本段裁前几帧：
        # 没有接点（或 seg 不符）就表示不续接上一段，一帧不裁。
        if not 场景续接 and 视频序号 > -1:
            try:
                from fxai_scene_relay import clear_relay
                clear_relay(视频序号)
            except Exception as e:
                print(f"[凤希AI] 续接清理失败：{type(e).__name__}: {e}")

        # 裁掉前 overlap 帧：取帧端与本节点都读本段对应接点 <视频序号:03d>.pt 的 overlap_frames，
        # 落盘时原样裁掉，每段净贡献推进步长，N 段累计不重不漏。没有续接文件则一帧不裁。
        overlap = 0
        if 视频序号 > -1:
            try:
                from fxai_scene_relay import relay_overlap_frames
                overlap = relay_overlap_frames(视频序号)
            except Exception as e:
                print(f"[凤希AI] 续接帧数读取失败：{type(e).__name__}: {e}")
        overlap = max(0, min(int(overlap), max(0, 图片序列.shape[0] - 1)))

        video_images = 图片序列[overlap:] if overlap > 0 else 图片序列
        save_audio = _trim_audio_front(音频, overlap, 帧率FPS) if overlap > 0 else 音频
        if overlap > 0:
            print(f"[凤希AI] 场景续接：裁掉前 {overlap} 帧，保存 {video_images.shape[0]} 帧")

        video_path = save_video(
            images=video_images,
            save_dir=target_dir,
            audio=save_audio,
            fps=帧率FPS,
            custom_num=视频序号,
        )

        # 场景续接：勾在本段 = 本段与下一段之间要续，写 <视频序号+1:03d>.pt
        # （末尾 5 帧像素 + 对应尾部音轨 + overlap_frames=5）；
        # 不勾 = 断开，接点已在开头清理过，这里不再重复删。
        if 场景续接 and 视频序号 > -1:
            try:
                from fxai_scene_relay import save_relay_frames
                save_relay_frames(图片序列, 视频序号, audio=音频, fps=帧率FPS, source=video_path)
            except Exception as e:
                print(f"[凤希AI] 续接点写入失败：{type(e).__name__}: {e}")

        del video_images, 图片序列
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            from fxai_release_resources import release_after_save
            release_after_save(index=视频序号)
        except Exception as e:
            print(f"[凤希AI] 自动清理缓存失败：{type(e).__name__}: {e}")

        if video_path and os.path.exists(video_path):
            try:
                if 视频序号 < 0:
                    fxai_task_store.save_result("video", save_subdir, [os.path.basename(video_path)])
                else:
                    fxai_task_store.broadcast("scene_saved", {
                        "scene_index": 视频序号,
                        "scene_count": 视频序号 + 1,
                        "path": video_path,
                        "message": f"第 {视频序号 + 1} 个场景视频已生成"
                    })
            except Exception as e:
                print(f"[凤希AI] 视频广播失败：{e}")

        return (video_path, target_dir)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
