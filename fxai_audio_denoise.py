# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

import os
import sys
import json
import tempfile
import subprocess
import numpy as np
import soundfile as sf
import torch


def _skill_module():
    home = os.path.expanduser("~")
    skill = os.path.join(home, ".workbuddy", "skills", "fxai-vocal-separate")
    cfg = os.path.join(home, ".workbuddy", "fxai_global.json")
    if os.path.isfile(cfg):
        try:
            with open(cfg, encoding="utf-8") as f:
                g = json.load(f)
            custom = g.get("skills_dir") or g.get("skill_dir")
            if custom and os.path.isfile(os.path.join(custom, "fxai-vocal-separate", "separate_vocals.py")):
                skill = os.path.join(custom, "fxai-vocal-separate")
        except Exception:
            pass
    p = os.path.join(skill, "separate_vocals.py")
    if not os.path.isfile(p):
        raise RuntimeError("找不到人声去噪实现：%s" % p)
    if skill not in sys.path:
        sys.path.insert(0, skill)
    import separate_vocals
    return separate_vocals


def _to_ndarray(waveform):
    w = waveform.detach().cpu().numpy()
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 1:
        w = w.reshape(-1, 1)
    if w.shape[0] in (1, 2):
        w = w.transpose(1, 0)
    w = np.squeeze(w)
    if w.ndim == 1:
        w = w.reshape(-1, 1)
    return w.astype(np.float32)


def denoise_audio_tensor(audio, mix=1.0, target_sr=None):
    """对 ComfyUI AUDIO 字典做一次 RNNoise 去噪，返回新的 AUDIO 字典。"""
    if not audio or mix <= 0:
        return audio
    mod = _skill_module()
    arr = _to_ndarray(audio["waveform"])
    sr = int(audio.get("sample_rate") or 44100)
    tmp = tempfile.mkdtemp(prefix="fxai_denoise_")
    src = os.path.join(tmp, "in.wav")
    dst = os.path.join(tmp, "out.wav")
    final = os.path.join(tmp, "final.wav")
    try:
        sf.write(src, arr, sr)
        mod.denoise_audio(src, dst, mix=mix)
        read_path = dst
        if target_sr and int(target_sr) != 48000:
            r = subprocess.run(
                [mod.ffmpeg_path(), "-y", "-v", "error", "-i", dst,
                 "-ar", str(int(target_sr)), "-ac", str(arr.shape[1]),
                 "-c:a", "pcm_s16le", final],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode != 0 or not os.path.isfile(final):
                raise RuntimeError("去噪后重采样失败：%s" % r.stderr.decode("utf-8", "replace")[-500:])
            read_path = final
        data, out_sr = sf.read(read_path, dtype="float32", always_2d=True)
        return {"waveform": torch.from_numpy(data.T.copy()).unsqueeze(0).float(),
                "sample_rate": int(out_sr)}
    finally:
        for f in (src, dst, final):
            if os.path.isfile(f):
                try:
                    os.remove(f)
                except Exception:
                    pass
        try:
            os.rmdir(tmp)
        except Exception:
            pass


class FxAiAudioDenoise:
    CATEGORY = "凤希AI/音频"
    FUNCTION = "run"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("音频",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "音频": ("AUDIO",),
                "混合比例": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "启用": ("BOOLEAN", {"default": True}),
            },
        }

    def run(self, 音频, 混合比例=1.0, 启用=True):
        if not 启用 or 音频 is None or 混合比例 <= 0:
            return (音频,)
        return (denoise_audio_tensor(音频, mix=混合比例),)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
