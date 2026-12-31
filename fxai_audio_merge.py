# ===================== 所有导入统一放在顶部 =====================
from fxai_sort_utils import natural_key as _natural_key
import os
import re
import torch
import subprocess
import tempfile
from fxai_audio_utils import load_wav_tensor
from fxai_audio_denoise import denoise_audio_tensor

# ===================== 工具函数 =====================
def get_empty_audio(sr=44100, channels=2):
    waveform = torch.zeros((1, channels, 1), dtype=torch.float32)
    return {"waveform": waveform, "sample_rate": sr}

def list_audios(target_dir):
    if not os.path.isdir(target_dir):
        return []
    pattern = re.compile(r'(.+)\.(mp3|wav|ogg|flac|m4a)$', re.IGNORECASE)
    files = []
    for f in sorted(os.listdir(target_dir), key=_natural_key):
        fp = os.path.join(target_dir, f)
        if os.path.isfile(fp) and pattern.match(f):
            files.append(f)
    return files

# ===================== 音频合并主类 =====================
class FxAiAudioMerge:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "文件夹路径": ("STRING", {"default": ""}),
                "总数量": ("INT", {"default": -1, "min": -1, "step": 1}),
                "目标采样率": ("INT", {"default": 44100, "min": 8000, "max": 96000}),
                "目标声道": ("INT", {"default": 2, "min": 1, "max": 2}),
                "音频去噪": ("BOOLEAN", {"default": False}),
                "去噪混合比例": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("合并音频",)
    FUNCTION = "merge_audios"
    CATEGORY = "凤希AI/音频"

    def merge_audios(self, 文件夹路径="", 总数量=-1, 目标采样率=44100, 目标声道=2,
                     音频去噪=False, 去噪混合比例=1.0):
        file_list_path = None
        temp_out = None
        try:
            if not 文件夹路径 or not os.path.isdir(文件夹路径):
                print("❌ 音频合并：目录不存在")
                return (get_empty_audio(目标采样率, 目标声道),)

            audio_files = list_audios(文件夹路径)
            if 总数量 > -1:
                audio_files = audio_files[:总数量]
            if not audio_files:
                print("❌ 音频合并：目录无音频文件")
                return (get_empty_audio(目标采样率, 目标声道),)

            with tempfile.NamedTemporaryFile(mode="w", delete=False, encoding="utf-8", suffix=".txt") as f:
                for fname in audio_files:
                    if '\n' in fname or '\r' in fname:
                        continue
                    fpath = os.path.join(文件夹路径, fname)
                    escaped_path = fpath.replace("'", "'\\''")
                    f.write('file \'{}\'\n'.format(escaped_path))
                file_list_path = f.name

            temp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name

            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "concat",
                "-safe", "0",
                "-i", file_list_path,
                "-ar", str(目标采样率),
                "-ac", str(目标声道),
                "-c:a", "pcm_s16le",
                "-y", temp_out
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8"
            )

            if result.returncode != 0 or not os.path.exists(temp_out):
                print(f"❌ FFmpeg 合并失败：{result.stderr}")
                return (get_empty_audio(目标采样率, 目标声道),)

            audio_out = load_wav_tensor(temp_out)

            print(f"✅ 合并完成：{len(audio_files)} 个音频 | 采样率:{audio_out['sample_rate']}Hz | {目标声道}声道")
            if 音频去噪 and 去噪混合比例 > 0:
                audio_out = denoise_audio_tensor(audio_out, mix=去噪混合比例, target_sr=目标采样率)
                print(f"✅ 合并后去噪完成 | 采样率:{audio_out['sample_rate']}Hz | 混合比例:{去噪混合比例}")
            return (audio_out,)

        except Exception as e:
            print(f"❌ 合并异常：{str(e)}")
            return (get_empty_audio(目标采样率, 目标声道),)

        finally:
            for p in [file_list_path, temp_out]:
                if p and os.path.exists(p):
                    os.unlink(p)