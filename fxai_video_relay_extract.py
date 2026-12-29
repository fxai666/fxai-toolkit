# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""
视频反推续接帧（返修复用）。

场景：分段视频生成到一半要返修某一段，但上一轮的续接 PT 已被保存节点清掉/覆盖，
或者续接的上一段是手工指定的某个视频。本节点从一个**已存在的视频文件**里取
末尾 N 帧（默认 1 帧）和同一段的尾部音轨，按 scene_relay 的 PT 格式落盘，
图生视频 V2 的「续接段序号」填同一个号即可接着它生成。

输入视频路径两种写法与「视频加载」节点一致：
  ① 直接填一个视频文件（如 fxai/video/sucai/002.mp4）→ 只读这个文件；
  ② 填一个目录 + 视频索引 → 取目录里排序后的第 N 个视频。
写端段号规则（与 scene_relay 一致）：
  返修第 N 段 → 续接段序号填 N → 覆盖写 scene_relay/<N:03d>.pt（payload seg=N，与保存节点同一套格式）。
  即「第 N 段按 seg=N 读 <N:03d>.pt，接点来自第 N-1 段的成片」。

对外接口（技能/脚本可直接调，路由统一注册在 fxai_api_utils.py）：
  POST /fxai/scene-relay/ensure   seg, video[, index, frames, fps, force]
      默认「有就跳过」；force=true 表示无论如何都重新生成。
  POST /fxai/scene-relay/delete   seg
      删掉该段的续接 PT（幂等，删多次不报错）。
  GET  /fxai/scene-relay/status   [seg]
      查一个段或全部段的续接 PT 配对信息。
Python 侧对应：ensure_relay / delete_relay / relay_status，节点也走同一套逻辑。
"""

import asyncio
import collections
import json
import os
import subprocess

import numpy as np
import torch
from aiohttp import web

from fxai_video_load import AUDIO_SAMPLE_RATE, FxAiVideoLoad
from fxai_scene_relay import _relay_path, save_relay_from_video


def probe_video_size(video_path):
    """ffprobe 取画面宽高，只取 v:0，失败直接抛错。"""
    cmd = [
        'ffprobe', video_path,
        '-hide_banner', '-loglevel', 'error',
        '-show_streams', '-select_streams', 'v:0',
        '-of', 'json',
    ]
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, shell=os.name == 'nt',
    )
    if not result.stdout:
        raise RuntimeError("ffprobe 读不到视频信息：" + video_path)
    streams = json.loads(result.stdout).get('streams') or []
    if not streams:
        raise RuntimeError("视频里没有画面流：" + video_path)
    return int(streams[0]['width']), int(streams[0]['height'])


def _read_exact(stream, size):
    """管道可能短读，凑够一帧再返回；读到 EOF 返回 None。"""
    buf = stream.read(size)
    if not buf:
        return None
    while len(buf) < size:
        more = stream.read(size - len(buf))
        if not more:
            return None
        buf += more
    return buf


def decode_tail_frames(video_path, count, fps=24):
    """只解视频尾部，取最后 count 帧，返回 [T,H,W,3] float32 张量（0~1）。

    -sseof 从文件尾往前找，配合比目标段落更长的余量（B 帧/关键帧），
    解出来后只留末尾 count 帧；用 deque 滚动丢弃，不会把整段视频留在内存。
    """
    width, height = probe_video_size(video_path)
    span = max(1.0, count * 2.0 / max(1, int(fps)))
    cmd = [
        'ffmpeg', '-sseof', '-%.3f' % span, '-i', video_path,
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-vsync', '0',
        '-hide_banner', '-loglevel', 'error', '-',
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        shell=os.name == 'nt',
    )
    frames = collections.deque(maxlen=count)
    frame_size = width * height * 3
    try:
        while True:
            buf = _read_exact(proc.stdout, frame_size)
            if buf is None:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3))
        stderr_out = proc.stderr.read().decode(errors="replace")
        proc.wait()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg 尾部抽帧失败：%s" % stderr_out[:300].strip())
    if not frames:
        return None
    arr = np.stack(list(frames), axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def decode_tail_audio(video_path, seconds):
    """抽同一段视频的尾部音轨，返回 ComfyUI AUDIO；无音轨返回 None。"""
    cmd = [
        'ffmpeg', '-sseof', '-%.3f' % seconds, '-i', video_path,
        '-vn', '-f', 'f32le', '-ar', str(AUDIO_SAMPLE_RATE), '-ac', '2',
        '-hide_banner', '-loglevel', 'error', '-',
    ]
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        shell=os.name == 'nt',
    )
    raw, _ = process.communicate()
    if process.returncode != 0 or not raw:
        print("[凤希AI] 视频反推续接帧：源视频无可用音轨，只存画面")
        return None
    samples = np.frombuffer(raw, dtype=np.float32)
    usable = samples.size - samples.size % 2
    if usable <= 0:
        return None
    stereo = samples[:usable].reshape(-1, 2)
    waveform = torch.from_numpy(np.ascontiguousarray(stereo.T)).unsqueeze(0).float()
    return {"waveform": waveform, "sample_rate": AUDIO_SAMPLE_RATE}


def extract_tail(video, index=-1, frames=1, fps=24):
    """解析路径 + 抽尾部帧/音轨，返回 (frames_tensor, audio, 源视频绝对路径)。"""
    video_path = FxAiVideoLoad.resolve_video_path(video, index)
    frames_tensor = decode_tail_frames(video_path, int(frames), fps=int(fps))
    if frames_tensor is None or frames_tensor.shape[0] == 0:
        raise RuntimeError("没有从视频尾部解出任何画面：" + video_path)
    # 音轨多取一点余量交给 save_relay_from_video 按 frames/fps 精裁
    audio = decode_tail_audio(video_path, max(frames_tensor.shape[0] * 2.0 / max(1, int(fps)), 0.5))
    return frames_tensor, audio, video_path


def inspect_relay(seg):
    """读 PT 里的配对信息（seg/from_seg/source/帧数/音轨），不存在返回 None。"""
    path = _relay_path(int(seg))
    if not os.path.isfile(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        return {"path": path, "error": "PT 损坏：%s" % e}
    audio = payload.get("audio")
    frames = payload.get("frames")
    return {
        "path": path,
        "seg": payload.get("seg"),
        "from_seg": payload.get("from_seg"),
        "source": payload.get("source") or "",
        "frames": int(frames.shape[0]) if frames is not None else 0,
        "has_audio": bool(isinstance(audio, dict) and audio.get("waveform") is not None),
        "fps": payload.get("fps"),
        "at": payload.get("at"),
    }


def ensure_relay(seg, video, index=-1, frames=1, fps=24, force=False):
    """幂等生成续接 PT。

    默认（force=False）：文件在且 seg 配对正确 → 直接跳过，不动源视频、不重复解码；
                        文件不在 / seg 对不上 / PT 损坏 → 重新生成。
    force=True：无论如何都重新生成（覆盖写）。
    返回 dict：action = skipped | created | rebuilt。
    """
    seg = int(seg)
    path = _relay_path(seg)
    existed = os.path.isfile(path)
    if existed and not force:
        meta = inspect_relay(seg) or {}
        if int(meta.get("seg") or -1) == seg:
            return {"action": "skipped", "seg": seg, "path": path,
                    "existed": True, "relay": meta}
        print("[凤希AI] 续接帧接口：%s 已更新为本段续接帧，重新生成" % path)

    frame_tensor, audio, video_path = extract_tail(video, index, frames, fps)
    pt_path = save_relay_from_video(seg, frame_tensor, audio, fps=int(fps), source=video_path)
    if not pt_path:
        raise RuntimeError("续接 PT 写入失败：" + video_path)
    return {
        "action": "rebuilt" if existed else "created",
        "seg": seg, "path": pt_path, "source": video_path,
        "frames": int(frame_tensor.shape[0]), "existed": existed,
        "relay": inspect_relay(seg),
    }


def delete_relay(seg):
    """删掉某段的续接 PT（幂等）；删完该段读端自动回落为硬切。"""
    seg = int(seg)
    path = _relay_path(seg)
    if not os.path.isfile(path):
        return {"action": "absent", "seg": seg, "path": path, "deleted": False}
    os.remove(path)
    print("[凤希AI] 续接帧接口：删除第 %d 段接点 %s" % (seg + 1, path))
    return {"action": "deleted", "seg": seg, "path": path, "deleted": True}


def relay_status(seg=None):
    """查一个段（带配对详情）或全部段（只列文件，不加载大张量）。"""
    if seg is not None:
        seg = int(seg)
        path = _relay_path(seg)
        return {"exists": os.path.isfile(path), "seg": seg, "relay": inspect_relay(seg)}
    target = _relay_path(0)
    parent = os.path.dirname(target)
    files = sorted(f for f in os.listdir(parent) if f.lower().endswith(".pt")) if os.path.isdir(parent) else []
    relays = []
    for name in files:
        full = os.path.join(parent, name)
        stem = os.path.splitext(name)[0]
        relays.append({
            "seg": int(stem) if stem.isdigit() else None,
            "path": full,
            "mtime": os.path.getmtime(full),
        })
    return {"count": len(relays), "relays": relays}


async def _relay_params(request):
    """POST 同时兼容 JSON body / 表单 / query，技能脚本怎么顺手怎么传。"""
    params = dict(request.query)
    if request.can_read_body:
        if "json" in (request.content_type or "").lower():
            try:
                params.update(await request.json() or {})
            except Exception:
                pass
        else:
            try:
                params.update(dict(await request.post()))
            except Exception:
                pass
    return params


def _as_int(value, name, default=None, required=False):
    if value in (None, ""):
        if required:
            raise ValueError("缺少参数 %s" % name)
        return default
    try:
        return int(value)
    except Exception:
        raise ValueError("参数 %s 必须是整数" % name)


async def relay_ensure_api(request):
    """POST /fxai/scene-relay/ensure —— 生成/跳过/强制重建续接 PT。"""
    try:
        p = await _relay_params(request)
        seg = _as_int(p.get("seg"), "seg", required=True)
        video = str(p.get("video") or p.get("视频路径") or "").strip()
        if not video:
            return web.json_response({"error": "缺少参数 video（视频路径）"}, status=400)
        index = _as_int(p.get("index"), "index", -1)
        frames = _as_int(p.get("frames"), "frames", 1)
        fps = _as_int(p.get("fps"), "fps", 24)
        force = str(p.get("force", False)).strip().lower() in (
            "1", "true", "yes", "on", "force", "强制", "重新生成", "覆盖")
        result = await asyncio.to_thread(ensure_relay, seg, video, index, frames, fps, force)
        return web.json_response({"success": True, **result})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        print("[凤希AI] 续接帧接口生成失败：%s: %s" % (type(e).__name__, e))
        return web.json_response({"error": "生成续接帧失败：%s" % e}, status=500)


async def relay_delete_api(request):
    """POST /fxai/scene-relay/delete —— 删除指定段的续接 PT。"""
    try:
        p = await _relay_params(request)
        seg = _as_int(p.get("seg"), "seg", required=True)
        result = await asyncio.to_thread(delete_relay, seg)
        return web.json_response({"success": True, **result})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        print("[凤希AI] 续接帧接口删除失败：%s: %s" % (type(e).__name__, e))
        return web.json_response({"error": "删除续接帧失败：%s" % e}, status=500)


async def relay_status_api(request):
    """GET /fxai/scene-relay/status —— 查配对状态（带 seg 查详情，不带列全部）。"""
    try:
        raw = request.query.get("seg")
        seg = _as_int(raw, "seg") if raw not in (None, "") else None
        result = await asyncio.to_thread(relay_status, seg)
        return web.json_response({"success": True, **result})
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    except Exception as e:
        print("[凤希AI] 续接帧接口查询失败：%s: %s" % (type(e).__name__, e))
        return web.json_response({"error": "查询续接帧失败：%s" % e}, status=500)


class FxAiVideoRelayExtract:
    """从指定视频提取尾部帧+音轨写入续接 PT，供返修段接着上一段生成。"""

    CATEGORY = "凤希AI/视频"
    FUNCTION = "run"

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "STRING", "INT")
    RETURN_NAMES = ("尾部帧", "尾部音频", "续接PT路径", "源视频路径", "实际帧数")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "视频路径": ("STRING", {
                    "default": "",
                    "tooltip": "① 直接填视频文件完整路径（如 fxai/video/sucai/002.mp4）\n"
                               "   → 只读这一个文件，视频索引失效；\n"
                               "② 填一个目录 → 按 视频索引 取排序后的第几个视频。\n"
                               "返修时通常指向上一段的成片。"}),
                "视频索引": ("INT", {
                    "default": -1, "min": -1,
                    "tooltip": "-1（默认）= 按上面填的路径读；填目录时等于取第一个。\n"
                               "0 及以上 = 目录里按文件名排序后的第几个视频（从 0 开始）。"}),
                "尾部帧数": ("INT", {
                    "default": 1, "min": 1, "max": 256,
                    "tooltip": "从视频末尾取几帧，默认 1 帧。\n"
                               "图生视频V2 的续接只用最后 1 帧锚第 0 帧，多帧主要供人工核对。"}),
                "续接段序号": ("INT", {
                    "default": 0, "min": 0,
                    "tooltip": "这份接点给哪一段用（从 0 开始），接循环的 index。\n"
                               "返修第 N 段就填 N：覆盖写 scene_relay/<N:03d>.pt（seg=N），\n"
                               "图生视频V2 的「续接段序号」填同一个 N 就能按 seg 读到。\n"
                               "例如返修第 3 段、要接第 2 段成片 → 本节点填 3，视频路径指 002.mp4。"}),
                "帧率": ("INT", {
                    "default": 24, "min": 1, "max": 120,
                    "tooltip": "尾音轨按「帧数 ÷ 帧率」秒截取，24 与保存节点成片帧率一致。"}),
            },
        }

    def run(self, 视频路径, 视频索引, 尾部帧数, 续接段序号, 帧率):
        # 节点走的是「强制重建」路径，与接口 ensure_relay(force=True) 同一套抽取逻辑
        frames, audio, video_path = extract_tail(视频路径, 视频索引, 尾部帧数, 帧率)
        actual = int(frames.shape[0])
        pt_path = save_relay_from_video(续接段序号, frames, audio, fps=int(帧率), source=video_path)
        if not pt_path:
            raise RuntimeError("续接 PT 写入失败：" + video_path)

        if audio is None:
            audio = {"waveform": torch.zeros((1, 2, 0), dtype=torch.float32),
                     "sample_rate": AUDIO_SAMPLE_RATE}
        print("[凤希AI] 反推续接帧完成：%d 帧" % actual)
        return (frames, audio, pt_path, video_path, actual)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # 每次执行都重读源视频并重写入 PT（返修时可能刚手工替换过成片）
        return float("nan")
