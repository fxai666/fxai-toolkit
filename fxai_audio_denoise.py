# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

import os
import shutil
import subprocess
import tempfile
import numpy as np
import soundfile as sf
import torch

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_REL = os.path.join("models", "denoise", "model.rnnn")
_ARNNDN_CACHE = {}


def _ffmpeg_candidates():
    res = []
    env = os.environ.get("FXAI_FFMPEG")
    if env:
        res.append(env)
    try:
        import folder_paths
        for name in ("ffmpeg", "ffmpeg.exe"):
            p = folder_paths.get_full_path("ffmpeg", name)
            if p:
                res.append(p)
    except Exception:
        pass
    w = shutil.which("ffmpeg")
    if w:
        res.append(w)
    for p in (os.path.join(_PLUGIN_DIR, "ffmpeg", "ffmpeg.exe"),
              os.path.join(_PLUGIN_DIR, "ffmpeg", "ffmpeg"),
              os.path.join(_PLUGIN_DIR, "ffmpeg.exe"),
              os.path.join(_PLUGIN_DIR, "ffmpeg")):
        res.append(p)
    out = []
    for p in res:
        if p and os.path.isfile(p) and p not in out:
            out.append(p)
    return out


def _has_arnndn(ff):
    if ff not in _ARNNDN_CACHE:
        try:
            r = subprocess.run([ff, "-hide_banner", "-filters"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, timeout=15)
            _ARNNDN_CACHE[ff] = "arnndn" in r.stdout
        except Exception:
            _ARNNDN_CACHE[ff] = False
    return _ARNNDN_CACHE[ff]


def _resolve_ffmpeg_and_model():
    cands = _ffmpeg_candidates()
    supported = [ff for ff in cands if _has_arnndn(ff)]
    if not supported:
        raise RuntimeError("找不到支持 arnndn 滤镜的 ffmpeg（可用 FXAI_FFMPEG 指定）")
    env_model = os.environ.get("FXAI_RNNN_MODEL")
    if env_model and os.path.isfile(env_model):
        return supported[0], env_model
    plugin_model = os.path.join(_PLUGIN_DIR, _MODEL_REL)
    if os.path.isfile(plugin_model):
        return supported[0], plugin_model
    for ff in supported:
        m = os.path.join(os.path.dirname(ff), "model.rnnn")
        if os.path.isfile(m):
            return ff, m
    try:
        import folder_paths
        for folder in folder_paths.get_folder_paths("models"):
            m = os.path.join(folder, "model.rnnn")
            if os.path.isfile(m):
                return supported[0], m
    except Exception:
        pass
    raise RuntimeError("未找到 RNNoise 模型 model.rnnn（可用 FXAI_RNNN_MODEL 指定）")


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


def _run_denoise(src, dst, mix=1.0, target_sr=None):
    ff, model = _resolve_ffmpeg_and_model()
    af = "aresample=48000,arnndn=m=%s:mix=%s" % (os.path.basename(model), mix)
    if target_sr and int(target_sr) != 48000:
        af += ",aresample=%d" % int(target_sr)
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-af", af, dst]
    r = subprocess.run(cmd, cwd=os.path.dirname(model), timeout=1800,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0 or not os.path.isfile(dst):
        raise RuntimeError("去噪失败：%s" % r.stderr.decode("utf-8", "replace")[-800:])


def denoise_audio_tensor(audio, mix=1.0, target_sr=None):
    if not audio or mix <= 0:
        return audio
    arr = _to_ndarray(audio["waveform"])
    sr = int(audio.get("sample_rate") or 44100)
    with tempfile.TemporaryDirectory(prefix="fxai_denoise_") as tmp:
        src = os.path.join(tmp, "in.wav")
        dst = os.path.join(tmp, "out.wav")
        sf.write(src, arr, sr)
        _run_denoise(src, dst, mix=mix, target_sr=target_sr)
        data, out_sr = sf.read(dst, dtype="float32", always_2d=True)
        return {"waveform": torch.from_numpy(data.T.copy()).unsqueeze(0).float(),
                "sample_rate": int(out_sr)}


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
