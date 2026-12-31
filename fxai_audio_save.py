# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

import os
import re
import gc
import torch
import numpy as np
import soundfile as sf
from datetime import datetime

import fxai_task_store
from fxai_audio_manager import get_audio_dir, safe_path_join


def save_audio(audio_dict, save_dir, custom_num=0):
    if custom_num < 0:
        filename = f"fxai_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    else:
        filename = f"{custom_num:03d}.wav"

    save_path = safe_path_join(save_dir, filename)
    if save_path is None:
        print("[凤希AI] 音频路径安全校验失败，禁止写入")
        return ""

    try:
        waveform = audio_dict["waveform"]
        sample_rate = audio_dict["sample_rate"]
        if isinstance(sample_rate, torch.Tensor):
            sample_rate = sample_rate.item()

        audio_np = waveform.detach().cpu().numpy()
        if audio_np.ndim == 3:
            audio_np = audio_np[0]
        if audio_np.ndim == 1:
            audio_np = audio_np.reshape(-1, 1)
        if audio_np.shape[0] in (1, 2):
            audio_np = audio_np.transpose(1, 0)
        audio_np = np.squeeze(audio_np)
        if audio_np.ndim == 1:
            audio_np = audio_np.reshape(-1, 1)

        sf.write(save_path, audio_np, sample_rate)
        duration = audio_np.shape[0] / float(sample_rate)
        dur_str = f"{int(duration // 60)}分{duration % 60:.1f}秒"
        label = f"第 {custom_num + 1} 段音频" if custom_num >= 0 else "音频"
        print(f"[凤希AI] ✅ {label}保存成功，保存路径：{save_path}，时长：{dur_str}")
        return save_path
    except Exception as e:
        print(f"[凤希AI] 音频保存失败：{e}")
        import traceback
        traceback.print_exc()
        return ""


class FxAiAudioSave:
    CATEGORY = "凤希AI/音频"
    FUNCTION = "run"

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("音频文件路径", "保存目录")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "音频": ("AUDIO",),
                "音频序号": ("INT", {"default": -1, "min": -1}),
                "保存目录": ("STRING", {"default": "tts"}),
            },
        }

    def run(self, 音频, 音频序号=-1, 保存目录="tts"):
        if 音频 is None:
            return ("", "")

        save_subdir = re.sub(r'[\\/*?:"<>|]', "", (保存目录 or "tts").strip()) or "tts"
        target_dir = get_audio_dir(save_subdir)

        audio_path = save_audio(音频, target_dir, 音频序号)

        del 音频
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        try:
            from fxai_release_resources import release_after_save
            release_after_save(index=音频序号)
        except Exception as e:
            print(f"[凤希AI] 自动清理缓存失败：{type(e).__name__}: {e}")

        if audio_path and os.path.exists(audio_path):
            try:
                if 音频序号 < 0:
                    fxai_task_store.save_result("audio", save_subdir, [os.path.basename(audio_path)])
                else:
                    fxai_task_store.broadcast("scene_saved", {
                        "scene_index": 音频序号,
                        "scene_count": 音频序号 + 1,
                        "path": audio_path,
                        "message": f"第 {音频序号 + 1} 个场景音频已生成"
                    })
            except Exception as e:
                print(f"[凤希AI] 音频广播失败：{e}")

        return (audio_path, target_dir)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
