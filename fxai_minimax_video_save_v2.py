# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# MiniMax H3 专用视频保存 V2：全部帧写入视频（不切过渡帧），
# 帧率固定 24、目录固定 sucai，默认取视频最后一帧作为过渡帧输出。

import os
import re
import torch
import numpy as np
from PIL import Image
import folder_paths
import subprocess
import tempfile
import io
import gc
import time
import wave
from datetime import datetime

import fxai_task_store

# 安全路径校验
def safe_path_join(base_dir, path):
    base_dir = os.path.abspath(base_dir)
    full_path = os.path.abspath(os.path.join(base_dir, path))
    if not full_path.startswith(base_dir):
        return None
    return full_path

# 获取视频保存目录
def get_video_dir(subdir=""):
    comfy_root = folder_paths.base_path
    base_dir = "fxai/video"
    target_dir = os.path.join(comfy_root, base_dir)

    if subdir:
        subdir = re.sub(r'[\\/*?:"<>|]', "", subdir)
        target_dir = os.path.join(target_dir, subdir)

    os.makedirs(target_dir, exist_ok=True)
    return target_dir

# 获取全局临时音频路径
def get_fixed_temp_audio_path():
    comfy_root = folder_paths.base_path
    temp_dir = os.path.join(comfy_root, "fxai/video/temp")
    os.makedirs(temp_dir, exist_ok=True)
    return os.path.join(temp_dir, "fxai_temp_audio.wav")

# NVENC 可用性探测（只探一次；显存被模型占满时探测失败，直接走 CPU，不冒运行期失败）
_NVENC_OK = None


def _probe_nvenc():
    global _NVENC_OK
    if _NVENC_OK is not None:
        return _NVENC_OK
    try:
        cmd = [
            'ffmpeg', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', '256x256', '-pix_fmt', 'rgb24', '-r', '24', '-i', '-',
            '-frames:v', '1', '-c:v', 'h264_nvenc', '-preset', 'p4',
            '-f', 'null', '-'
        ]
        p = subprocess.run(cmd, input=b'\x00' * (256 * 256 * 3),
                           capture_output=True, timeout=20)
        _NVENC_OK = (p.returncode == 0)
    except Exception:
        _NVENC_OK = False
    return _NVENC_OK


# 音频张量转WAV：纯 Python wave 直写，省一次 ffmpeg 子进程（实测 0.05s → 0.002s）
def audio_tensor_to_wav(audio_dict):
    waveform = audio_dict["waveform"]
    sample_rate = int(audio_dict["sample_rate"])
    if waveform.ndim == 3 and waveform.shape[0] == 1:
        waveform = waveform.squeeze(0)
    w = waveform.detach().cpu().numpy()
    if w.ndim == 1:
        channels = 1
        pcm = (np.clip(w, -1.0, 1.0) * 32767.0).astype('<i2')
    else:
        channels = w.shape[0]
        pcm = (np.clip(np.ascontiguousarray(w.T), -1.0, 1.0) * 32767.0).astype('<i2')
    temp_path = get_fixed_temp_audio_path()
    with wave.open(temp_path, 'wb') as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())
    return temp_path


# 分块流式喂帧：每块 20 帧做 D2H→uint8→直写 stdin，
# 峰值内存只有一块（约 0.3G），不再整段分配 float32×2 + uint8（约 3.6G）；
# 同时 GPU 传输与 ffmpeg 编码重叠，实测转换还比整段 numpy 快近一倍。
def _encode_frames(images, total_frames, cmd_head, cmd_mid, cmd_tail):
    cmd = list(cmd_head) + list(cmd_mid) + list(cmd_tail)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024 * 10
    )
    batch_size = 20
    try:
        for i in range(0, total_frames, batch_size):
            u8 = (images[i:i + batch_size] * 255.0).clamp_(0, 255).to(torch.uint8).numpy()
            proc.stdin.write(u8.tobytes())
            del u8
    except BrokenPipeError:
        pass  # 让下面的 returncode / stderr 报出真实原因
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        stderr_out = proc.stderr.read().decode(errors="replace")
        proc.wait()
    if proc.returncode != 0:
        return False, stderr_out
    return True, ""


# 音频张量转WAV（ffmpeg 兜底，wave 直写失败时用）
def audio_tensor_to_wav_ffmpeg(audio_dict):
    try:
        waveform = audio_dict["waveform"]
        sample_rate = audio_dict["sample_rate"]

        if waveform.ndim == 3 and waveform.shape[0] == 1:
            waveform = waveform.squeeze(0)

        waveform_np = waveform.cpu().numpy()

        if waveform_np.ndim == 1:
            channels = 1
            audio_data = waveform_np.astype(np.float32)
        else:
            channels = waveform_np.shape[0]
            audio_data = np.ascontiguousarray(waveform_np.T).astype(np.float32)

        raw_pcm = audio_data.tobytes()
        temp_path = get_fixed_temp_audio_path()

        cmd = [
            'ffmpeg', '-y',
            '-f', 'f32le',
            '-ar', str(sample_rate),
            '-ac', str(channels),
            '-i', 'pipe:0',
            '-c:a', 'pcm_s16le',
            temp_path
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        try:
            proc.stdin.write(raw_pcm)
        finally:
            proc.stdin.close()
            proc.wait()

        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd)

        return temp_path
    except Exception as e:
        print(f"[凤希AI] FFmpeg音频转换失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return ""

# 视频合成：全部帧写入，不切过渡帧；显卡 NVENC 优先，显存不足/失败自动回退 CPU medium
def save_video(images, save_dir, audio, fps=24, custom_num=0):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if custom_num < 0:
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"fxai_{time_str}.mp4"
    else:
        filename = f"{custom_num:03d}.mp4"

    save_path = safe_path_join(save_dir, filename)
    if save_path is None:
        print("[凤希AI] 视频路径安全校验失败，禁止写入")
        return ""

    images = torch.as_tensor(images)
    total_frames = images.shape[0]
    if total_frames == 0:
        print("[凤希AI] 视频合成失败，没有有效帧")
        return ""

    height, width = images.shape[1], images.shape[2]
    temp_wav = None
    try:
        if isinstance(audio, dict) and "waveform" in audio:
            try:
                temp_wav = audio_tensor_to_wav(audio)
            except Exception as e:
                print(f"[凤希AI] wave直写音频失败，改用ffmpeg：{e}")
                temp_wav = audio_tensor_to_wav_ffmpeg(audio)
            audio = temp_wav

        has_audio = isinstance(audio, str) and os.path.exists(audio)
        cmd_head = [
            'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-s', f'{width}x{height}',
            '-pix_fmt', 'rgb24',
            '-r', str(fps),
            '-i', '-'
        ]
        # 一次式封装：rawvideo + wav 直接出带音轨 mp4，省掉 temp_video 写读与第二次 ffmpeg。
        # 帧数由 stdin 精确喂 total_frames 帧后 EOF 决定，不要加 -frames:v：
        # Linux ffmpeg 4.4 上 -frames:v 达到上限会提前结束输出，音频滤镜队列里
        # 未编码的帧被直接丢弃，音轨只剩前面一截（实测每段短 0.4~2.8s 不等）。
        # 长度以画面为准：画面 D = 帧数/帧率 是精确的（-r fps + stdin EOF）。
        # ① apad=whole_dur=D 补齐短音轨，避免 -shortest 砍掉视频尾帧；
        # ② -t D 硬收，音轨比画面长时也被裁到 D。
        # 不要写成裸 `-af apad -shortest`：apad 不带 whole_dur 是无限长，会挂死。
        cmd_tail = []
        if has_audio:
            dur = total_frames / float(fps)
            cmd_tail += [
                '-map', '0:v:0', '-map', '1:a:0',
                '-c:a', 'aac', '-b:a', '192k',
                '-af', 'apad=whole_dur=%.6f' % dur,
                '-t', '%.6f' % dur,
            ]
        else:
            cmd_tail += ['-an']
        cmd_tail += ['-movflags', '+faststart', save_path]

        audio_input = ['-i', audio] if has_audio else []
        backends = []
        if _probe_nvenc():
            backends.append((
                'GPU(NVENC)',
                audio_input,
                ['-c:v', 'h264_nvenc', '-preset', 'p4', '-tune', 'hq',
                 '-cq', '17', '-pix_fmt', 'yuv420p']
            ))
        backends.append((
            'CPU(libx264 medium)',
            audio_input,
            ['-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
             '-pix_fmt', 'yuv420p']
        ))

        t0 = time.time()
        ok = False
        used = ''
        last_err = ''
        for name, extra_input, vopts in backends:
            ok, last_err = _encode_frames(images, total_frames, cmd_head,
                                          extra_input + vopts, cmd_tail)
            used = name
            if ok:
                break
            print(f"[凤希AI] {name} 编码失败，回退下一档：{last_err[:300]}")
        if not ok:
            raise RuntimeError(f"所有编码后端均失败：{last_err[:500]}")
        print(f"[凤希AI] 视频编码完成：{used}，{total_frames} 帧，耗时 {time.time() - t0:.2f}s")

    except Exception as e:
        print(f"[凤希AI] 视频合成失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return ""
    finally:
        if temp_wav and isinstance(temp_wav, str) and os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except Exception:
                pass

    gc.collect()
    print(f"[凤希AI] 视频成功保存：{save_path}")
    return save_path


class FxAiMiniMaxVideoSaveV2:
    CATEGORY = "凤希AI/MiniMax"
    FUNCTION = "run"

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("过渡帧", "视频文件路径", "保存目录")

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
                # 场景续接：勾在「接缝的前一段」上。本段勾了 → 写 <视频序号+1:03d>.pt（seg=视频序号+1），下一段自动接上；
                # 本段不勾 → 只删 <视频序号+1:03d>.pt（存在才删），下一段硬切。接缝只有一个判断点，就在这一行。
                "场景续接": ("BOOLEAN", {
                    "default": False,
                    "label_on": "续下一段", "label_off": "断开",
                    "tooltip": "勾上 = 本段末尾 1 帧连音轨写到 scene_relay/<视频序号+1:03d>.pt（seg=视频序号+1），下一段自动接着它生成。\n"
                               "不勾 = 断开：删掉 <视频序号+1:03d>.pt（存在才删），下一段硬切（不影响上一段的接缝）。\n"
                               "接「影视剧场数据解析 / 场景加载器」的「场景续接」，按行跟着勾选走；\n"
                               "不接线 = 断开（默认不写续接帧）。"}),
                # 续帧固定 1 帧：读端只用最后一帧锚第 0 帧，多存无收益且白占盘
                # （5 帧 .pt 约 2GB）。续帧帧数不对外暴露控件。
                # 清理缓存是代码内置行为，不对外暴露开关。
            },
        }

    def run(self, 图片序列, 视频序号, 音频, 保存目录="sucai", 场景续接=False):
        if 图片序列 is None:
            return (图片序列, "", "")

        save_subdir = re.sub(r'[\\/*?:"<>|]', "", (保存目录 or "sucai").strip()) or "sucai"
        target_dir = get_video_dir(save_subdir)

        # 全部帧进视频；过渡帧 = 整个图片序列的最后一帧（始终只返回一帧）
        # 必须 clone！切片是 view，跟整段共享 storage，整段就永远释放不掉。
        video_images = 图片序列
        过渡帧 = 图片序列[-1:].clone()

        video_path = save_video(
            images=video_images,
            save_dir=target_dir,
            audio=音频,
            fps=24,
            custom_num=视频序号,
        )

        # 场景续接：勾在本段 = 本段与下一段之间要续。写 <视频序号+1:03d>.pt（seg=视频序号+1），给下一段读。
        # 不勾 = 本段之后断开：删掉本段本该留的接点（那个文件归本段处置，不是别人的）。
        # 必须在 del 之前，落盘/清理失败都不影响成片本身。
        if 视频序号 > -1:
            try:
                from fxai_scene_relay import save_relay, clear_relay
                if 场景续接:
                    # count 不传 → save_relay 用 RELAY_FRAMES=1，只存末尾 1 帧
                    save_relay(图片序列, 音频, 视频序号, 24, source=video_path)
                else:
                    clear_relay(视频序号)
            except Exception as e:
                print(f"[凤希AI] 续接帧处理失败：{type(e).__name__}: {e}")

        del video_images, 图片序列
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 存完必定清：只踢执行缓存（帧张量）+ 清显存池，模型权重一律不碰。
        # 同一轮 prompt 的缓存永不淘汰，不清跑十几段就顶穿容器内存被 OOM 杀掉。
        # 无条件执行、无开关。
        try:
            from fxai_release_resources import release_after_save
            release_after_save(index=视频序号)
        except Exception as e:
            print(f"[凤希AI] 自动清理缓存失败：{type(e).__name__}: {e}")

        if video_path and os.path.exists(video_path):
            try:
                if 视频序号 < 0:
                    # 保存结果（持久化+广播）
                    fxai_task_store.save_result("video", save_subdir, [os.path.basename(video_path)])
                else:
                    # 广播过程信息：当前第几个场景
                    fxai_task_store.broadcast("scene_saved", {
                        "scene_index": 视频序号,
                        "scene_count": 视频序号 + 1,
                        "path": video_path,
                        "message": f"第 {视频序号 + 1} 个场景视频已生成"
                    })
            except Exception as e:
                print(f"[凤希AI] 视频广播失败：{e}")

        return (过渡帧, video_path, target_dir)
		
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")