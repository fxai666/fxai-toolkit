import os
import re
import time
import shutil
import subprocess
import torch
import numpy as np
import folder_paths
import gc
import fxai_task_store

def safe_path_join(base_dir, path):
    base_dir = os.path.abspath(base_dir)
    full_path = os.path.abspath(os.path.join(base_dir, path))
    return full_path if full_path.startswith(base_dir) else None


def probe_duration(path):
    """取媒体时长（秒）。探测失败返回 0.0。

    用于把音轨补/裁到**画面长度**，这样收尾不依赖 -shortest
    （-shortest 在音轨比画面短一点时会把视频尾部帧砍掉）。
    """
    try:
        r = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=nw=1:nk=1', path],
            capture_output=True, text=True, timeout=60)
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def get_merge_output_dir():
    comfy_root = folder_paths.base_path
    target_dir = os.path.join(comfy_root, "fxai", "video", "merged")
    os.makedirs(target_dir, exist_ok=True)
    return target_dir

def get_fixed_temp_audio_path():
    comfy_root = folder_paths.base_path
    temp_dir = os.path.join(comfy_root, "fxai", "video", "temp")
    os.makedirs(temp_dir, exist_ok=True)
    return os.path.join(temp_dir, "fxai_merge_temp_audio.wav")

def audio_tensor_to_wav_ffmpeg(audio_dict):
    gc.collect()
    try:
        waveform = audio_dict["waveform"]
        sample_rate = audio_dict["sample_rate"]

        if waveform.ndim == 3 and waveform.shape[0] == 1:
            waveform = waveform.squeeze(0)

        waveform_np = waveform.cpu().numpy().astype(np.float32)

        if waveform_np.ndim == 1:
            audio_data = np.stack([waveform_np, waveform_np], axis=1)
        else:
            channels, samples = waveform_np.shape
            if channels == 1:
                mono = waveform_np[0]
                audio_data = np.stack([mono, mono], axis=1)
            else:
                audio_data = waveform_np[:2].T

        audio_data = np.ascontiguousarray(audio_data)
        temp_path = get_fixed_temp_audio_path()
        pcm_temp = temp_path + ".pcm"

        with open(pcm_temp, "wb") as f:
            f.write(audio_data.tobytes())

        cmd = [
            'ffmpeg', '-y',
            '-hide_banner', '-loglevel', 'error',
            '-f', 'f32le',
            '-ar', str(sample_rate),
            '-ac', '2',
            '-i', pcm_temp,
            '-c:a', 'pcm_s16le',
            temp_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if os.path.exists(pcm_temp):
            os.remove(pcm_temp)

        if result.returncode == 0 and os.path.exists(temp_path):
            return temp_path
        else:
            print(f"[凤希AI] ffmpeg错误: {result.stderr}")
            return ""

    except Exception as e:
        print(f"[凤希AI] 音频转换失败：{e}")
        return ""

# --------------------------
# 替换视频音频
# --------------------------
def replace_video_audio(video_path, audio_path):
    if not os.path.exists(video_path) or not os.path.exists(audio_path):
        return video_path

    base, ext = os.path.splitext(video_path)
    temp_video = f"{base}_temp{ext}"
    if os.path.exists(temp_video):
        os.remove(temp_video)
        
    try:
        # 画面长度为准：音轨补静音到画面时长再硬收到同一时长。
        # 裸 -shortest 会在音轨短一点时砍掉视频尾部帧；这里按画面时长补静音再硬收。
        dur = probe_duration(video_path)
        tail = (['-af', 'apad=whole_dur=%.6f' % dur, '-t', '%.6f' % dur]
                if dur > 0 else [])
        cmd = [
            'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
            '-i', video_path, '-i', audio_path,
            '-c:v', 'libx264', '-preset', 'slow', '-crf', '17',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k', '-ac', '2',
            '-map', '0:v:0', '-map', '1:a:0',
        ] + tail + [
            '-movflags', '+faststart',
            temp_video
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=3600)
        shutil.copy2(temp_video, video_path)
    except Exception as e:
        print(f"[凤希AI] 音频替换失败：{e}")
    finally:
        if os.path.exists(temp_video):
            os.remove(temp_video)
    return video_path

def get_video_files(source_dir, max_count=0):
    if not os.path.isdir(source_dir):
        return []

    exts = ('.mp4', '.webm', '.mov', '.avi')

    def sort_key(f):
        m = re.search(r"(\d+)", f)
        return (int(m.group(1)), f) if m else (float("inf"), f)

    files = sorted((f for f in os.listdir(source_dir) if f.lower().endswith(exts)), key=sort_key)

    # 分段文件的标准命名是「纯数字.mp4」（000.mp4 / 001.mp4 …）。
    # 目录里一旦混进源视频、参考片这类「带后缀」的文件（如 002_file.mp4），
    # 它的数字键会和 002.mp4 撞成同一个 2，被插到分段序列中间，
    # 于是 max_count 只取前 N 个时真正的尾段被挤出合并列表；
    # 而且源片分辨率/编码通常和分段不同，进 concat -c copy 会让 DTS 回退，
    # 后续所有段的时间戳塌成同一个值（画面慢放、尾部丢帧）。
    # 所以：只要目录里存在纯数字命名，就只认这些，其余一律不当分段。
    numbered = [f for f in files if re.fullmatch(r"\d+", os.path.splitext(f)[0])]
    if numbered:
        files = numbered

    if max_count > 0:
        files = files[:max_count]
    return [os.path.normpath(safe_path_join(source_dir, f)) for f in files]

# --------------------------
# 视频合并主函数
# --------------------------
def merge_videos(source_dir, output_name, max_count=0, audio=None):
    gc.collect()
    videos = []
    list_path = None
    output_path = None
    audio_wav = None
    temp_concat = None

    try:
        source_dir = os.path.normpath(source_dir)
        videos = get_video_files(source_dir, max_count)
        output_dir = get_merge_output_dir()
        output_name = re.sub(r'[\\/*?:"<>|]', "", output_name.strip())
        output_path = os.path.join(output_dir, f"{output_name}.mp4")

        if not videos:
            print("[凤希AI] 视频合并，未找到视频文件")
            return None

        # 生成拼接列表（统一用 / 分隔符，避免 Windows ffmpeg 报错）
        list_path = os.path.join(source_dir, "merge_list.txt")
        with open(list_path, "w", encoding="utf-8") as f:
            for p in videos:
                f.write(f"file '{p}'\n")

        # 带音频合并
        if audio and isinstance(audio, dict) and "waveform" in audio:
            temp_concat = os.path.join(output_dir, "temp_no_audio.mp4")

            # copy 拼接
            cmd_concat = [
                'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                '-f', 'concat', '-safe', '0', '-i', list_path,
                '-c:v', 'copy', '-an',
                '-movflags', '+faststart',
                temp_concat
            ]
            result = subprocess.run(cmd_concat, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                print(f"[凤希AI] 视频合并失败: {result.stderr.strip()}")
                return None

            audio_wav = audio_tensor_to_wav_ffmpeg(audio)
            if not audio_wav or not os.path.exists(audio_wav):
                return None

            # 画面长度为准：temp_concat 是 copy 过来的定长，先探出它的时长 D，
            # 音轨补静音到 D 再硬收到 D。
            # 不要写成裸 `-af apad -shortest`：apad 不带 whole_dur 是无限长，
            # 配合 -c:v copy 时 -shortest 收不住，ffmpeg 会满核空转写不完（实测挂死）。
            dur = probe_duration(temp_concat)
            tail = (['-af', 'apad=whole_dur=%.6f' % dur, '-t', '%.6f' % dur]
                    if dur > 0 else [])

            cmd_final = [
                'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                '-i', temp_concat,
                '-i', audio_wav,
                '-c:v', 'copy',
                '-c:a', 'aac', '-b:a', '192k', '-ac', '2',
                '-map', '0:v:0', '-map', '1:a:0',
            ] + tail + [
                '-movflags', '+faststart',
                output_path
            ]
            subprocess.run(cmd_final, check=True, capture_output=True, text=True, timeout=3600)

        # 无音频直接拼接
        else:
            cmd_concat = [
                'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                '-f', 'concat', '-safe', '0', '-i', list_path,
                '-c', 'copy',
                '-movflags', '+faststart',
                output_path
            ]
            result = subprocess.run(cmd_concat, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                print(f"[凤希AI] 视频合并失败: {result.stderr.strip()}")
                return None

        return output_path

    except Exception as e:
        print(f"[凤希AI] 视频合并失败{str(e)}")
        return None

    finally:
        # 清理临时文件
        for f in [list_path, temp_concat]:
            if f and os.path.exists(f):
                os.remove(f)
        gc.collect()

# ==========================================================================

class FxAiVideoMerger:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "源视频文件夹路径": ("STRING", {"default": ""}),
                "文件数量": ("INT", {"default": 1, "min": 1, "step": 1}),
                "名称前缀": ("STRING", {"default": "fxai"}),
            },
            "optional": {
			    "刷新标记": ("INT", {"forceInput": True}),
                "音频": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("视频本地路径",)
    FUNCTION = "run"
    CATEGORY = "凤希AI/视频"

    def run(self, 源视频文件夹路径, 文件数量=1, 名称前缀="fxai",刷新标记=0, 音频=None):
        time_str = time.strftime("%Y%m%d_%H%M%S")
        final_name = f"{名称前缀}_{time_str}"
        
        if not os.path.isdir(源视频文件夹路径):
            print("[凤希AI] 错误：路径不是文件夹")
            return ("",)

        video_path = merge_videos(源视频文件夹路径, final_name, 文件数量, 音频)
        if video_path and os.path.exists(video_path):
            print(f"[凤希AI] ✅ 视频已合并，任务已结束：{video_path}")
            # 【与图片/音频一致】合并完成后统一入库 + WS 广播
            try:
                fxai_task_store.save_result("video", "merged", [os.path.basename(video_path)])
            except Exception as e:
                print(f"[凤希AI] 视频合并保存失败：{e}")
        else:
            print("[凤希AI] ❌ 视频合并失败")
            
        gc.collect()
        return (video_path or "",)
		
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")