# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""
场景续接点：段间引导帧的统一落盘读写工具。

被多个节点内部调用，不作为独立节点暴露：
  - FxAiMiniMaxVideoSaveV2 / FxAiMiniMaxH3VideoSaveLatentRelay：存本段时落末尾帧 + 音轨
  - FxAiVideoSegmentLoad / FxAiColorCalibrate：读 overlap_frames 决定向前多取几帧、裁前几帧
  - FxAiMiniMaxImageToVideoV2 / FxAiMiniMaxRelayLatentInject：读 frames，有几张就编码成几个 video token 写进 AV latent 前缀
  - FxAiVideoRelayExtract：视频反推续接帧的写入与查询

🔴 统一格式（2026-12-29 起）：所有写端共用一种 payload（由 _write_relay_payload 产出），
不再区分 1 帧/5 帧/AV latent 三套文件，按段号命名 scene_relay/<seg:03d>.pt：
  {
      "frames": [T, H, W, 3] 末尾 RGB 像素张量,
      "audio":  {"waveform": ..., "sample_rate": ...} 对应尾部音轨（没有则为 None）,
      "fps": int,
      "seg": 这份文件供第几段读,
      "from_seg": 哪一段写出来的,
      "source": 成片文件名,
      "at": 写入时刻,
      "overlap_frames": 仅「向前多取、落盘要裁掉」的续接重叠帧数（如 5）；
                        1 帧锚 / 反推提取不写此字段
  }
各读端按需自己转换：要像素直接用 frames，要 AV latent 前缀就用视频 VAE
编码 frames 末尾 5 帧、音频 VAE 编码 audio 末尾片断，无需再在写端做 VAE 往返。

按段号命名 + seg 严格配对：
  第 N 段保存（视频序号 N）写 <N+1:03d>.pt（seg=N+1），第 N+1 段读 <N+1:03d>.pt；
  读写各管各的文件，单独重跑某一段不会覆盖自己下轮要读的接点。
  读端核对 payload 的 seg == 当前续接段序号，对不上就按独立生成。

判断只在写端：表格里「场景续接」勾在第 N 行 = 第 N 段与第 N+1 段之间要续。
  勾 → 写 <N+1:03d>.pt（seg=N+1）；不勾 → 只删 <N+1:03d>.pt（存在才删）。读端按段号找文件 + seg 配对。

用 .pt 而不是 mp4：内存张量直接落盘，零损失、无 YUV 往返，音轨同存。
N 帧对齐到 H3 合法网格 17k+5（5, 22, 39, 56...）。
"""

import os
import time

import torch

from fxai_minimax_video_save_v2 import get_video_dir

RELAY_SUBDIR = "scene_relay"
RELAY_FRAMES = 1   # 老 V2 保存节点：只存末尾 1 帧锚第 0 帧
# 末尾 5 帧 AV latent 续接（官方 LightX2V 5 帧重叠口径）：
# H3 的 FRAME_PER_TOKEN=(1,4,4,4,4)、FRAME_RESCALE=5/3，末尾 2 个 video latent token
# 的时间跨度 = 5/3*(1+4) = 25/3 = 5 个像素帧 * 5/3，正好对应末尾 5 帧；
# 音频 latent 40Hz / 24fps，5 帧 ≈ 8 个 audio_t。
# 统一存像素后，这两个常量供读端按需把 5 帧像素 + 音轨转回 AV latent。
RELAY_OVERLAP_FRAMES = 5
RELAY_LATENT_T = 2
RELAY_AUDIO_T = 8

_LEGACY_SUFFIXES = ("_frames", "_latent")   # 旧三套格式的后缀，清理时顺手移除


def _relay_path(段序号, suffix=""):
    """按段号返回接点路径：<段号:03d>.pt（如第 1 段读 001.pt、第 2 段写 002.pt）。

    suffix 仅为兼容旧调用签名保留，不参与命名。
    """
    target = get_video_dir(RELAY_SUBDIR)
    return os.path.join(target, "%03d.pt" % int(段序号))


def _remove_legacy(path, also_log=False):
    """清掉旧三套格式留下的 <NNN>_frames.pt / <NNN>_latent.pt。"""
    stem, ext = os.path.splitext(path)
    for sfx in _LEGACY_SUFFIXES:
        old = stem + sfx + ext
        if os.path.isfile(old):
            os.remove(old)
            if also_log:
                print("[凤希AI] 清理旧格式续接接点：%s" % old)


def clear_relay(段序号):
    """只删「视频序号+1」那一份接点（存在才删），及它的旧格式后缀残留。"""
    path = _relay_path(int(段序号) + 1)
    if os.path.isfile(path):
        os.remove(path)
        print("[凤希AI] 清理残留续接帧：%s" % path)
    _remove_legacy(path, also_log=True)


def clear_relay_latent(段序号):
    """兼容别名：统一格式后 latent 不再单独成文件，直接清对应段接点。"""
    clear_relay(段序号)


def clear_relay_frames(段序号):
    """兼容别名：统一格式后图片不再单独成文件，直接清对应段接点。"""
    clear_relay(段序号)


def _align_h3(n):
    """向下对齐到 H3 合法网格 17k+5：5, 22, 39, 56..."""
    n = max(5, int(n))
    while n % 17 != 5:
        n -= 1
    return n


def _flatten_luma(frames):
    """把续帧各帧的亮度拉到同一灰阶（取帧均值作基准），只消帧间差、不动整体色阶。

    续帧是上一段解码输出的末尾 N 帧，帧与帧之间仍有 ±1~2 灰阶的走势。
    保留此工具供读入端按需调用（默认落盘原样存）。
    """
    if frames is None or frames.shape[0] < 2:
        return frames
    g = frames.to(torch.float32)
    luma = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
    base = float(luma.mean())
    delta = base - luma.mean(dim=(1, 2))
    out = g + delta.view(-1, 1, 1, 1)
    return out.clamp_(0.0, 1.0).to(frames.dtype)


def _write_relay_payload(path, frames, audio, fps, seg, from_seg, source, overlap_frames=None):
    """scene_relay PT 的统一落盘格式。所有写端共用，避免格式漂移。"""
    payload = {
        "frames": frames,
        "audio": audio,
        "fps": int(fps),
        # 配对信息：seg=这份文件供第几段读，from_seg=哪一段写出来的，at=写入时刻
        "seg": int(seg),
        "from_seg": int(from_seg),
        "source": os.path.basename(str(source)) if source else "",
        "at": time.time(),
    }
    if overlap_frames is not None:
        payload["overlap_frames"] = int(overlap_frames)
    torch.save(payload, path)
    return path


def _tail_audio(audio, count, fps):
    """按末尾 count / fps 秒精裁音轨，并 .clone() 切断 storage。"""
    if not isinstance(audio, dict) or "waveform" not in audio:
        return None
    sr = int(audio.get("sample_rate") or 44100)
    samples = int(round(count / float(fps) * sr))
    waveform = audio["waveform"]
    _wav_src = waveform[..., -samples:] if waveform.shape[-1] > samples else waveform
    return {"waveform": _wav_src.detach().cpu().clone(), "sample_rate": sr}


def _read_payload(seg, log=False):
    """读取统一接点并核对 seg；log=True 时命中打印实际文件名与段号。"""
    seg = int(seg)
    if seg < 0:
        return None
    path = _relay_path(seg)
    name = os.path.basename(path)
    if not os.path.isfile(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print("[凤希AI] 第 %d 段续接文件读取失败：%s: %s"
              % (seg + 1, type(e).__name__, e))
        return None
    p_seg = payload.get("seg")
    if p_seg is not None and int(p_seg) != seg:
        return None
    if log:
        print("[凤希AI] 第 %d 段续接上一段 %s 继续生成" % (seg + 1, name))
    return payload


def save_relay_from_video(段序号, frames, audio, fps=24, source=""):
    """把从**指定视频**解出的尾部帧写进 <段序号:03d>.pt，供图生视频V2按同号读取。

    与 save_relay 的差别：
      1. 这里的 <段序号> 是**读端段号**（返修第 N 段就传 N，seg=N）；
         save_relay 收的是写端段号，内部 +1 后才落盘。
      2. 不做 17k+5 帧数对齐：给用户挑视频/挑帧数用的通用提取，要几帧存几帧；
         V2 读端只用最后一帧锚第 0 帧，多帧也按原样存。
      3. 音轨按末尾 count/fps 秒裁，与 save_relay 完全一致。
      4. 不写 overlap_frames：返修提取不触发取帧端向前多取 / 落盘裁帧。
    """
    if frames is None or frames.shape[0] == 0:
        return ""
    tail = frames.detach().cpu().clone()   # 切断 storage，防止切片把整段视频带进 PT
    tail_audio = _tail_audio(audio, tail.shape[0], fps)
    path = _relay_path(段序号)
    _write_relay_payload(path, tail, tail_audio, fps,
                         段序号, int(段序号) - 1, source)
    print("[凤希AI] 第 %d 段反推续接帧：%d 帧 → %s"
          % (int(段序号) + 1, tail.shape[0], path))
    return path


def save_relay(frames, audio, 段序号, fps=24, count=RELAY_FRAMES, source=""):
    """老 V2 保存节点：把本段末尾 count 帧连同音轨写进统一接点，返回路径。

    source：本段成片路径，只取文件名记进 pt，读端打印出来供人工核对配对。
    不写 overlap_frames：V2 保存节点只锚第 0 帧，不裁前 5 帧。
    """
    if frames is None or frames.shape[0] == 0:
        return ""
    count = max(1, int(count))
    if count > 1:
        count = _align_h3(count)
    count = min(count, frames.shape[0])
    if count < 1:
        return ""
    # 🔴 .clone() 一个都不能省：frames[-count:] 是切片视图，torch.save 按 storage 落盘
    # 会把整段视频带进去（1 帧就写出 1.94GB）。clone 强制切成独立小块。
    tail = frames[-count:].detach().cpu().clone()
    tail_audio = _tail_audio(audio, count, fps)
    path = _relay_path(int(段序号) + 1)
    _write_relay_payload(path, tail, tail_audio, fps,
                         int(段序号) + 1, int(段序号), source)
    print("[凤希AI] 第 %d 段续接帧已存：%d 帧 → 第 %d 段"
          % (int(段序号) + 1, tail.shape[0], int(段序号) + 2))
    return path


def _tail_frames_for_overlap(frames, count=None):
    """取末尾 min(count, len(frames)) 帧并 .clone() 切断 storage。"""
    if frames is None or frames.shape[0] == 0:
        return None
    count = int(RELAY_OVERLAP_FRAMES if count is None else count)
    count = min(count, int(frames.shape[0]))
    return frames[-count:].detach().cpu().clone()


def save_relay_frames(frames, 段序号, audio=None, fps=24, source=""):
    """写统一续接接点：末尾 5 帧像素 + 对应尾部音轨 + overlap_frames=5。

    取帧端按 overlap_frames 向前多取 5 帧，落盘端按同字段裁前 5 帧，
    图生视频 V2 在续接重绘强度 < 1 时把同一份 frames/audio 按需 VAE 编码成 AV latent 前缀。
    """
    tail = _tail_frames_for_overlap(frames)
    if tail is None:
        return ""
    tail_audio = _tail_audio(audio, tail.shape[0], fps)
    seg = int(段序号) + 1
    path = _relay_path(seg)
    _write_relay_payload(path, tail, tail_audio, fps, seg, int(段序号), source,
                         overlap_frames=tail.shape[0])
    _remove_legacy(path)
    print("[凤希AI] 第 %d 段写入续接接点 %s（供第 %d 段读取）"
          % (int(段序号) + 1, os.path.basename(path), seg + 1))
    return path


def len_from_video_t(video_t):
    """H3 video latent token 数 → 对应像素帧数（17k+5 网格）。

    video_latent_t(n) = ((n-5)//17)*5 + 2，反解：n = 17*((t-2)//5) + 5。
    2 token → 5 帧，7 → 22 帧，12 → 39 帧，与 _align_h3 一致。
    """
    video_t = max(2, int(video_t))
    return 17 * ((video_t - 2) // 5) + 5


def relay_overlap_frames(段序号):
    """读统一接点声明的 overlap_frames；没有/段号不符返回 0。

    供取帧端决定向前多取几帧、保存节点决定裁前几帧。只读帧数，不解码视频。
    """
    payload = _read_payload(段序号)
    if payload is None:
        return 0
    overlap = payload.get("overlap_frames")
    if overlap is not None:
        return max(0, int(overlap))
    # 老格式兼容：若接点里存的是 video latent token，按 token 数反推
    v = payload.get("video")
    if v is not None and v.ndim == 5:
        return len_from_video_t(int(v.shape[2]))
    return 0


def load_relay_payload(段序号, log=False):
    """读统一接点的完整 payload（seg 校验）；供读端按需转成像素/关键帧/AV latent。"""
    return _read_payload(段序号, log=log)
