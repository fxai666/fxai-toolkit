# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 视频分段用的公共层：探针、按帧解码、按帧切段。
# 「视频分段器V1」和「视频分段加载」共用这一份，段边界只在这里算一次，
# 两边不会各自取整跑偏。

import json
import math
import os
import subprocess

import numpy as np
import torch
import folder_paths

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.mpeg', '.mpg', '.webm')
AUDIO_SAMPLE_RATE = 44100

# 末段合并阈值（秒）的取值约定：
#   -1（自动）  按平均分段时长定——超过 10 秒按 5 秒，否则按 3 秒
#    0         不合并  末段剩多少算多少（角色替换、超分这类按段吃显存的链路用这个）
#   >0         这个秒数（含）以下的末段并入前一段
TAIL_MERGE_AUTO = -1.0
# 自动档的两个阈值；改动会连带改变存量工作流的分段结果，不要随意动
TAIL_MERGE_AUTO_LONG = 5.0
TAIL_MERGE_AUTO_SHORT = 3.0
TAIL_MERGE_AUTO_LONG_DUR = 10.0


# MiniMax H3 分段续接固定占用 2 个 video latent token = 5 帧（17k 推进 + 5 = 17k+5 合法窗口）
H3_RELAY_FRAMES = 5


def align_down_h3(frames):
    """最大的 17k+5 <= frames（MiniMax H3 合法帧数网格）。"""
    if frames < 5:
        return 5
    return 17 * ((frames - 5) // 17) + 5


def align_down_17(frames):
    """最大的 17k <= frames。"""
    return 17 * (max(0, int(frames)) // 17)


def h3_step_frames(frames, 分段续接=False):
    """MiniMax 推进步长：分段续接只是开关，公式固定。

    分段续接 = False：普通分段，按 17k+5 向下对齐。
    分段续接 = True ：推进固定 17k = align_down_17(frames)，首段固定 17k+5 = 推进 + H3_RELAY_FRAMES。
                     实际续接张数以本段接点 <视频序号:03d>.pt 的 overlap_frames（按 seg 配对）为准；
                     取帧端相对落盘起点向前取、凑成 17k+5 生成窗口，保存裁前同样张数回到 17k。
    """
    return max(17, align_down_17(frames)) if 分段续接 else max(5, align_down_h3(frames))


def align_down_ltx(frames):
    """最大的 8k+1 <= frames（LTX latent 时间步长 8，length 下限 9）。"""
    if frames <= 9:
        return 9
    return 8 * ((frames - 1) // 8) + 1


def round_half_up(value):
    """四舍五入，与前端 JS 的 Math.round 一致。"""
    return int(math.floor(float(value) + 0.5))


def segment_frames(avg_dur, fps, model, 分段续接=False):
    """每段落盘帧数（推进步长），生成与保存按同一张数一一对应。

    标准      平均分段时长 × 源帧率，四舍五入到帧
    LTX       同上，再向下对齐到 8k+1
    MiniMax   平均分段时长 × 源帧率，向下对齐到 17k+5

    分段续接 = True（MiniMax 分段续接模式）：推进固定 17k、
    首段固定 17k+5（推进 + H3_RELAY_FRAMES）全量落盘、其余各段按 17k 落盘；
    取帧端按本段接点 <视频序号:03d>.pt 实际张数相对落盘起点向前取，凑成 17k+5 生成窗口，
    保存裁前同样张数回到 17k。
    分段续接 = False = 普通 17k+5 分段。
    其他模型分支保持原算法，后续按模型扩展各自的续接口径。
    """
    name = str(model or "").strip().lower()
    raw = round_half_up(avg_dur * fps)
    if name in ("minimax", "minimax h3", "h3"):
        return h3_step_frames(raw, 分段续接)
    if name == "ltx":
        return max(1, align_down_ltx(raw))
    return max(1, raw)


def parse_keyframe_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw = value
    else:
        text = str(value).strip()
        if not text:
            return []
        parsed = json.loads(text)
        raw = parsed.get("keyframes", []) if isinstance(parsed, dict) else parsed
    return [max(0.0, float(x)) for x in raw]


def resolve_tail_merge_seconds(avg_dur, model=None, explicit=None):
    """末段合并阈值（秒）。explicit 就是节点上「末段合并秒数」的原始值。

    -1 / 空 = 自动（平均分段时长超过 10 秒按 5 秒，否则按 3 秒）；
    0 = 不合并；>0 = 按这个秒数。
    model 保留为第二个位置参数，调用方按原顺序传参即可，阈值与它无关。
    """
    try:
        value = float(explicit)
    except (TypeError, ValueError):
        value = TAIL_MERGE_AUTO
    if value >= 0:
        return value
    return TAIL_MERGE_AUTO_LONG if avg_dur > TAIL_MERGE_AUTO_LONG_DUR else TAIL_MERGE_AUTO_SHORT


def build_frame_segments(total_frames, fps, keyframes, skip_initial, include_tail,
                         avg_split, avg_dur, model, tail_merge=None, 分段续接=False):
    """返回 [(start_frame, frame_count), ...]。

    段与段首尾相接：下一段的 start 永远等于上一段的 start+count。
    循环取完既不漏帧，也不会把上一段的尾帧再当成下一段的首帧。

    分段续接 = True（MiniMax 分段续接）：推进固定 17k，
    首段固定 17k+5（推进 + H3_RELAY_FRAMES）全量落盘、其余各段按 17k 落盘；
    末段合并仍按「末段合并秒数」老规则走（不足阈值并入倒数第二段）。
    取帧端按本段接点 <视频序号:03d>.pt 实际张数相对落盘起点向前取、凑成 17k+5 生成窗口，
    保存裁前同样张数回到 17k。
    """
    fps = max(float(fps), 1e-6)
    total_frames = max(1, int(total_frames))

    # 关键帧 → 帧号边界，落在两端之外的丢弃
    markers = []
    seen = set()
    for sec in keyframes or []:
        frame = round_half_up(max(0.0, float(sec)) * fps)
        if 0 < frame < total_frames and frame not in seen:
            seen.add(frame)
            markers.append(frame)
    markers.sort()

    points = [0] + markers + [total_frames]
    segments = [(points[i], points[i + 1] - points[i]) for i in range(len(points) - 1)]

    if skip_initial and len(segments) > 1:
        segments = segments[1:]
    if not include_tail and len(segments) > 1:
        segments = segments[:-1]

    min_frames = max(1, round_half_up(0.1 * fps))
    segments = [seg for seg in segments if seg[1] >= min_frames] or [(0, total_frames)]

    if not (avg_split and avg_dur > 0):
        return segments

    # 平均分段只在「跳过首段/去掉尾段」之后的区间里重新等分
    span_start = segments[0][0]
    span_end = segments[-1][0] + segments[-1][1]
    step = segment_frames(avg_dur, fps, model, 分段续接)
    relay_on = bool(分段续接) and str(model or "").strip().lower() in ("minimax", "minimax h3", "h3")

    # 分段续接：首段按 17k+5（step + H3_RELAY_FRAMES）全量落盘，其余各段按 17k（step）推进。
    # 推进步长 17k、首段单独加 H3_RELAY_FRAMES；
    # 末段合并仍按「末段合并秒数」原规则走，不额外截断源视频尾部。
    out = []
    cursor = span_start
    first = True
    while cursor < span_end:
        take = (step + H3_RELAY_FRAMES) if (relay_on and first) else step
        take = min(take, span_end - cursor)
        out.append((cursor, take))
        cursor += take
        first = False

    # 末段太短并入前一段。阈值由「末段合并秒数」决定：
    #   自动(-1)：>10 秒按 5 秒，否则 3 秒；
    #   0       ：不并，末段剩多少算多少；
    #   >0      ：按填的秒数。
    # 并进去会把那一段拉长，显存峰值跟着变高。
    tail_seconds = resolve_tail_merge_seconds(avg_dur, model, tail_merge)
    threshold = round_half_up(tail_seconds * fps) if tail_seconds > 0 else 0
    if threshold > 0 and len(out) >= 2 and out[-1][1] <= threshold:
        prev_start, prev_count = out[-2]
        out[-2] = (prev_start, prev_count + out[-1][1])
        out.pop()
    return out


def list_input_video_files():
    """input 目录下的视频，返回相对路径（子目录/文件名），供面板和 API 用。"""
    input_dir = folder_paths.get_input_directory()
    if not input_dir or not os.path.isdir(input_dir):
        return []
    discovered = []
    for root, _dirs, files in os.walk(input_dir):
        for filename in files:
            if filename.lower().endswith(VIDEO_EXTENSIONS):
                full_path = os.path.join(root, filename)
                discovered.append(os.path.relpath(full_path, input_dir).replace("\\", "/"))
    return sorted(discovered)


def rel_video_path(video_path):
    """绝对路径 → 相对 input 目录的写法；不在 input 下就原样返回。

    分段器输出这个值，工作流换台机器跑时路径照样成立。
    """
    input_dir = folder_paths.get_input_directory()
    if not input_dir:
        return video_path
    try:
        rel = os.path.relpath(os.path.abspath(video_path), os.path.abspath(input_dir))
    except ValueError:
        return video_path
    if rel.startswith(".."):
        return video_path
    return rel.replace("\\", "/")


def resolve_video_path(raw):
    """相对 input 的「子目录/文件名」、/开头（相对 ComfyUI 根）、绝对路径，都认。"""
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        raise RuntimeError("「视频文件」没填。选一个视频，或填 input 目录下的相对路径。")
    if os.path.isfile(text):
        return os.path.abspath(text)

    candidates = []
    if text.startswith("/"):
        candidates.append(os.path.join(folder_paths.base_path, text.lstrip("/\\")))
    else:
        candidates.append(os.path.join(folder_paths.get_input_directory(), text))
        candidates.append(os.path.join(folder_paths.base_path, "fxai", "video", text))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise RuntimeError(f"找不到视频文件：{text}")


def _parse_rate(text):
    try:
        num, den = str(text).split("/")
        num, den = float(num), float(den)
        return num / den if den else 0.0
    except Exception:
        return 0.0


def _pick_fps(stream, duration, frames):
    """在 r_frame_rate / avg_frame_rate / 帧数÷时长 之间挑真实帧率。

    有些容器把 r_frame_rate 写成 timebase 而不是帧率：手机录屏、二次转码的
    HEVC 常见标 240/1，实际是 30fps。照 r_frame_rate 走，55 秒的片子会被
    当成 6.9 秒，「10 秒一段」变成每段 2260 帧，整条只切出 1 段。

    帧数÷时长是实际值，拿它当裁判：标称值和它差超过 5% 就丢掉。
    NTSC 23.976 与 23.98 只差 0.02%，不会被误杀；240 与 30 差 8 倍，
    一定被杀掉。
    """
    nominal = [r for r in (_parse_rate(stream.get('avg_frame_rate')),
                           _parse_rate(stream.get('r_frame_rate'))) if r > 0]
    if frames > 0 and duration > 0:
        measured = frames / duration
        if not nominal:
            return measured
        best = min(nominal, key=lambda r: abs(math.log(r / measured)))
        return measured if abs(math.log(best / measured)) > 0.05 else best
    return nominal[0] if nominal else 30.0


def probe_video(video_path):
    cmd = [
        'ffprobe', video_path,
        '-hide_banner', '-loglevel', 'error',
        '-show_streams', '-show_format',
        '-of', 'json',
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, shell=os.name == 'nt')
    if not result.stdout:
        raise RuntimeError(f"ffprobe 读不到这个视频：{video_path}\n{result.stderr.strip()}")

    info = json.loads(result.stdout)
    stream = next((s for s in info.get('streams', []) if s.get('codec_type') == 'video'), None)
    if stream is None:
        raise RuntimeError(f"这个文件里没有视频流：{video_path}")

    duration = float(stream.get('duration') or 0.0) or float(info.get('format', {}).get('duration') or 0.0)
    total = int(stream.get('nb_frames') or 0)
    fps = _pick_fps(stream, duration, total)
    frames = total or round_half_up(duration * fps)
    if frames <= 0:
        raise RuntimeError(f"读不出这个视频的帧数：{video_path}")

    return {
        "path": video_path,
        "fps": round(fps, 6),
        "width": int(stream.get('width') or 0),
        "height": int(stream.get('height') or 0),
        "duration": round(duration, 6),
        "frames": frames,
    }


# ===================== H265(HEVC) → H264 预转码（上传入口统一调用） =====================

def get_ffmpeg_bin():
    """优先取 ComfyUI 模型目录里的 ffmpeg，否则回退系统 PATH。"""
    try:
        p = folder_paths.get_full_path("ffmpeg", "ffmpeg")
        if p and os.path.exists(p):
            return p
    except Exception:
        pass
    return "ffmpeg"


def get_ffprobe_bin():
    try:
        p = folder_paths.get_full_path("ffmpeg", "ffprobe")
        if p and os.path.exists(p):
            return p
    except Exception:
        pass
    return "ffprobe"


def detect_video_codec(video_path):
    """读首个视频流的编码名（hevc / h264 / vp9 ...）；读不到返回 None。

    仅用于上传后的「验证」：确认是不是 H265，不是就不动它。
    """
    cmd = [
        get_ffprobe_bin(), video_path,
        '-hide_banner', '-loglevel', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name',
        '-of', 'json',
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, shell=os.name == 'nt')
    except Exception as e:
        print(f"[凤希AI] ffprobe 执行异常，跳过 H265 检测：{e}")
        return None
    if not result.stdout:
        return None
    try:
        streams = json.loads(result.stdout).get('streams', [])
        if streams:
            return (streams[0].get('codec_name') or '').lower()
    except Exception:
        return None
    return None


def _nvenc_available():
    """懒检测：本机 ffmpeg 是否带 NVIDIA NVENC H264 硬件编码器（需 nvidia 显卡 + 编译支持）。"""
    if not hasattr(_nvenc_available, "_cached"):
        try:
            out = subprocess.run([get_ffmpeg_bin(), '-hide_banner', '-encoders'],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 text=True, shell=os.name == 'nt')
            _nvenc_available._cached = 'h264_nvenc' in out.stdout
        except Exception:
            _nvenc_available._cached = False
    return _nvenc_available._cached


def transcode_hevc_to_h264(src_path, dst_path):
    """把 H265(hevc) 源转成 H264 的 mp4，成功返回 True。

    优先用 NVIDIA NVENC 硬件编码（cuda 硬解 H265 → nvenc 硬编 H264，几乎不吃 CPU、
    比 libx264 快数倍）；不可用时或失败时自动回退 CPU libx264（保留 -pix_fmt yuv420p
    以兼容 4:4:4 源）。输出统一为 H264 / yuv420p / aac / +faststart。

    GPU 流水线用 -hwaccel cuda，少数 H265 源（特殊 profile / 10bit 边缘情况）硬解会
    失败 → 直接回退 CPU，不影响上传。
    """
    if _nvenc_available():
        # 全 GPU 流水线：硬件解 H265 → nvenc 编码 H264。
        # 硬件解码只产出 yuv420，自动规避 high profile 不支持 4:4:4 的问题。
        cmd = [
            get_ffmpeg_bin(), '-y', '-hide_banner', '-loglevel', 'error',
            '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
            '-i', src_path,
            '-c:v', 'h264_nvenc', '-profile:v', 'high', '-preset', 'p4', '-cq', '23',
            '-c:a', 'aac', '-movflags', '+faststart',
            dst_path,
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, shell=os.name == 'nt')
        except Exception as e:
            print(f"[凤希AI] NVENC 转码执行异常，回退 CPU：{e}")
            return _transcode_cpu(src_path, dst_path)
        if proc.returncode == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            print(f"[凤希AI] H265→H264 已用 GPU(NVENC) 转码：{dst_path}")
            return True
        print(f"[凤希AI] NVENC 转码失败，改用 CPU（ffmpeg 返回 {proc.returncode}）")
        return _transcode_cpu(src_path, dst_path)
    return _transcode_cpu(src_path, dst_path)


def _transcode_cpu(src_path, dst_path):
    """CPU 软编码兜底（libx264）。保留 -pix_fmt yuv420p 兼容 4:4:4 源。"""
    cmd = [
        get_ffmpeg_bin(), '-y', '-hide_banner', '-loglevel', 'error',
        '-i', src_path,
        '-c:v', 'libx264', '-profile:v', 'high', '-preset', 'medium', '-crf', '23',
        '-pix_fmt', 'yuv420p',   # 强制 4:2:0：兼容所有播放器，且避开 high profile 不支持 4:4:4 的报错
        '-c:a', 'aac', '-movflags', '+faststart',
        dst_path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, shell=os.name == 'nt')
    except Exception as e:
        print(f"[凤希AI] H265→H264 转码执行异常：{e}")
        return False
    if proc.returncode != 0:
        print(f"[凤希AI] H265→H264 转码失败：ffmpeg 返回 {proc.returncode}")
        return False
    return os.path.exists(dst_path) and os.path.getsize(dst_path) > 0


def _start_seconds(start_frame, fps):
    """帧号 → ffmpeg 定位秒数。

    定位点取「目标帧与前一帧的正中间」，即 (start - 0.5) / fps：

    - -ss 用输入侧定位时，ffmpeg 会丢弃时间戳早于定位点的帧（ts < seek）。
      取半帧偏置后，目标帧（ts = start/fps）一定大于定位点，不会被丢；
      前一帧（ts = (start-1)/fps）一定小于定位点，也不会被多带进来。
    - 不能用 start/fps + 0.0001 这种「往帧起点后面挪一点」的写法：
      目标帧的时间戳等于帧起点，会被判成「早于定位点」整帧丢掉，
      再靠 -frames:v 往后多取一帧硬凑段长——内容整体前移一帧，
      末段没有多余帧可凑，于是整条片少一帧（每段都少首帧）。
    - start = 0 时直接返回 0：半帧偏置在 0 之前没有帧可丢，且 -ss 负值不合法。
    """
    start = int(start_frame)
    if start <= 0:
        return 0.0
    return max(0.0, (start - 0.5) / fps)


def decode_frame_range(video_path, start_frame, frame_count, fps, width, height):
    cmd = [
        'ffmpeg',
        '-ss', f'{_start_seconds(start_frame, fps):.6f}',
        '-i', video_path,
        '-frames:v', str(max(1, int(frame_count))),
        '-f', 'rawvideo',
        '-pix_fmt', 'rgb24',
        '-vsync', '0',
        '-hide_banner', '-loglevel', 'error',
        '-',
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               shell=os.name == 'nt')
    raw, err = process.communicate()
    if process.returncode != 0 and not raw:
        raise RuntimeError(f"ffmpeg 解码失败：{err.decode('utf-8', 'ignore').strip()}")

    frame_size = width * height * 3
    count = len(raw) // frame_size
    if count <= 0:
        raise RuntimeError(f"这一段没解到帧：start={start_frame} frames={frame_count}")
    buffer = np.frombuffer(raw[:count * frame_size], dtype=np.uint8)
    frames = buffer.reshape(count, height, width, 3).astype(np.float32) / 255.0
    return torch.from_numpy(frames)


def decode_audio_range(video_path, start_frame, frame_count, fps):
    """抽同一段的音轨；没有音轨返回 None。

    起止和画面用同一套换算，两边的段长才会一致，配音不会错位。
    """
    duration = max(1e-6, int(frame_count) / fps)
    cmd = [
        'ffmpeg',
        '-ss', f'{_start_seconds(start_frame, fps):.6f}',
        '-i', video_path,
        '-t', f'{duration:.6f}',
        '-vn',
        '-f', 'f32le',
        '-ar', str(AUDIO_SAMPLE_RATE),
        '-ac', '2',
        '-hide_banner', '-loglevel', 'error',
        '-',
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               shell=os.name == 'nt')
    raw, _ = process.communicate()
    if not raw:
        print(f"[凤希AI] 视频没有音轨，音频输出为空：{video_path}")
        return None

    samples = np.frombuffer(raw, dtype=np.float32)
    samples = samples[:samples.size - samples.size % 2].reshape(-1, 2)
    waveform = torch.from_numpy(np.ascontiguousarray(samples.T)).unsqueeze(0).float()
    return {"waveform": waveform, "sample_rate": AUDIO_SAMPLE_RATE}


def format_time(seconds):
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - minutes * 60:06.3f}"


def format_fps(fps):
    """帧率显示：整数就不带小数点，23.976 这种才保留三位。

    素材基本都是 24/25/30，写成 24.000 看着像有小数；但真遇到
    NTSC 的 23.976 又不能砍成 24，所以只在非整数时才带小数。
    """
    value = float(fps)
    return f"{value:.0f}" if abs(value - round(value)) < 1e-6 else f"{value:.3f}"
