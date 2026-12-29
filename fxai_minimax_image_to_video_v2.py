# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# MiniMax H3 本地图生视频 V2：首帧/尾帧关键帧 + 外置音频参考。
# 首尾帧作为关键帧（几何锚定，minimax_keyframes）；
# 外置音频按官方 ref2va 的 ref_audio 条件注入（永远干净的参考音频行），
# 提示词里用 <Audio 1> 引用它，模型据此驱动口型并生成配套音频流。

import hashlib
import math
import os
import re
import time

import torch
import torchaudio

import nodes
import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers
from fxai_image_utils import normalize_images
import fxai_color_calibrate

FPS = 24
AUDIO_LATENT_FPS = 40
AUDIO_SAMPLE_RATE = 32000
VOICE_REF_MAX_SECONDS = 10  # 音色参考模式外置参考音频最长秒数（防跟读+控序列长度）
VOICE_REF_MAX_T = VOICE_REF_MAX_SECONDS * AUDIO_LATENT_FPS
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344


def align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    frame_count = align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def _validate_media_tags(prompt, ref_items, ignore_video=False):
    """校验提示词里的 <Picture/Video/Audio N> 标签与已组装素材数量匹配。

    官方 tokenizer 按 ref_items 顺序独立计数（image->Picture、audio->Audio、video->Video）。
    提示词引用该类型的最大序号超出实际数量时，报错说明需要几个、实际传了几个。
    """
    counts = {"image": 0, "audio": 0, "video": 0}
    for item in ref_items:
        kind = item.get("type")
        if kind in counts:
            counts[kind] += 1
    tag_re = re.compile(r"<\s*(?:Picture|Image|Video|Audio)\s*(\d+)\s*>", re.IGNORECASE)
    needed = {"image": 0, "audio": 0, "video": 0}
    for m in tag_re.finditer(prompt or ""):
        media = re.sub(r"[^A-Za-z]", "", m.group(0)).lower()
        kind = "image" if media in ("picture", "image") else media
        if kind in needed:
            needed[kind] = max(needed[kind], int(m.group(1)))
    names = {"image": "图片(Picture)", "audio": "音频(Audio)", "video": "视频(Video)"}
    missing = []
    for kind, want in needed.items():
        if kind == "video" and ignore_video:
            # 开关开着时参考视频不进文本编码，提示词里的 <Video 1> 只是纯文本标记
            continue
        if want > counts[kind]:
            missing.append(f"{names[kind]}需要 {want} 个，实际只有 {counts[kind]} 个")
    if missing:
        raise ValueError("提示词引用的素材不足：" + "；".join(missing))


# ---------------------------------------------------------------- 文本编码缓存
# 为什么要按「素材指纹」而不是只按提示词：
# 参考视频的抽帧是以**视觉 token** 形式进文本编码器的（comfy/text_encoders/minimax.py
# 第 169 行起，每 2 帧一个 vision block，带 <x.x seconds> 时间戳），提示词排在最后
# 去 attend 这些媒体 token。所以同一句提示词，不同段的参考视频会编出**不同的条件**。
# 只按提示词 MD5 做键 = 把第一段的视频条件冻给后面所有段，动作引导全错。
# 键里带上素材指纹后，命中范围是「提示词 + 参考图 + 抽帧像素 + 时间戳」完全一致：
# 重跑同一段（崩溃续跑、只改种子/LoRA 强度/步数/采样器）能直接复用。
_TEXT_CACHE = {}
_TEXT_CACHE_MAX = 4          # 每条几十 MB，留最近 4 条够用

# 可选开关（不进工作流）：参考视频的抽帧不进文本编码器的视觉 token，
# 只保留 minimax_refs 的 VAE latent 通道。开了以后文本条件每段恒定 → 缓存能命中。
_NO_TEXT_VIDEO = os.environ.get("FXAI_H3_NO_TEXT_VIDEO", "") not in ("", "0")


def _ref_items_digest(ref_items):
    """把参与文本编码的素材压成 MD5 指纹（图片像素、视频抽帧、时间戳、顺序）。"""
    h = hashlib.md5()
    for item in ref_items:
        h.update(str(item.get("type", "?")).encode())
        data = item.get("data")
        if data is not None:
            t = data if torch.is_tensor(data) else torch.as_tensor(data)
            h.update(repr(tuple(t.shape)).encode())
            # 量化成 uint8 再哈希：内容一致就一致，比 fp32 省 4 倍时间
            u8 = (t.detach().to("cpu", torch.float32).clamp(0, 1) * 255).round().to(torch.uint8)
            h.update(u8.contiguous().numpy().tobytes())
        ts = item.get("timestamps")
        if ts:
            h.update(repr([round(float(x), 3) for x in ts]).encode())
    return h.hexdigest()


def _resize(image, width, height, crop):
    # image [B, H, W, C] -> [B, height, width, 3]
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _prepare_image(image, width, height, crop):
    # 已在外部对齐到目标尺寸的图原样使用（仍裁剪到 3 通道）；否则兜底缩放
    img = image[:1, ..., :3]
    if img.shape[1] != height or img.shape[2] != width:
        img = _resize(img, width, height, crop)
    return img


def _tone_similarity(first, tail):
    """复用公共相似度门禁，与自参考梯度校正同一判据。"""
    return fxai_color_calibrate.tone_similarity(first, tail)


def _match_first_to_tail(first, tail):
    """首尾帧同时存在时的色阶折中：只保留「同场景才校」的门禁，
    灰阶 / 对比度 / 色温 / 色调 / 饱和度统一走公共色彩标定工具。

    首尾帧是相隔整段的两个不同时刻，只有明暗结构高度一致（同场景）才做折中；
    换镜头 / 换场景交由 _tone_similarity 门禁拦下，不把首帧硬套到另一画面。
    强度 0.5：两张都是用户给定的参考图，只向尾帧拉一半，保留各自意图。
    最大偏移 40.8 灰阶 * 0.5 = 等效 ±20.4 灰阶，与旧口径一致。
    """
    if _tone_similarity(first, tail) <= 0.9:
        return first
    out = fxai_color_calibrate.calibrate_sequence(
        first[:1, ..., :3], tail[:1, ..., :3],
        最大偏移=40.8, 匹配对比度=True, 匹配强度=0.5,
        平滑窗口=1, 跳过前帧=0,
    )
    if out is None or out is first:
        return first
    return out.to(first.dtype)


def adapt_canvas(width, height):
    """参考视频的画布适配：768 短边 + 768*1344 面积上限，每轴取整到 32。

    与官方 ref2va 同款。参考视频不放大（调用方另做判断），只做等比适配，
    避免小素材被拉大后多出无意义的参考 token。
    """
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _empty_av_latent(width, height, length, batch_size=1):
    frame_count, latent_t, audio_t = temporal_shape(length)
    video = torch.zeros([batch_size, 24, latent_t, height // 16, width // 16],
                        device=comfy.model_management.intermediate_device())
    audio = torch.zeros([batch_size, 32, 2, audio_t],
                        device=comfy.model_management.intermediate_device())
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, frame_count


def _encode_ref_audio(audio_vae, audio):
    """外置音频 -> ([1, 32, 2, T] 音频潜变量, 参考时长 T)。

    DAC 编码器期望 stereo 双声道输入 [B, 2, L]；mono 先复制成双声道再编码。
    """
    waveform = audio["waveform"]  # [B, C, L]
    sr = audio["sample_rate"]
    vae_sr = getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE)
    if sr != vae_sr:
        waveform = torchaudio.functional.resample(waveform, sr, vae_sr)
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    if waveform.shape[-1] == 0:
        raise ValueError("参考音频为空（0 个采样），请检查接入的音频是否有效")
    z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [B, C, L] -> [B, L, C]，包装层 encode 期望
    return z, z.shape[-1]


def _fit_audio_latent(encoded, template):
    """把编码音频 latent 适配到目标 audio_t，与模板同 device/dtype。"""
    if encoded.shape[1:-1] != template.shape[1:-1]:
        raise ValueError(
            f"音频潜变量布局不匹配：got {tuple(encoded.shape)}，目标 {tuple(template.shape)}"
        )
    target_t = template.shape[-1]
    if encoded.shape[-1] > target_t:
        encoded = encoded[..., :target_t]
    elif encoded.shape[-1] < target_t:
        pad = encoded.new_zeros((*encoded.shape[:-1], target_t - encoded.shape[-1]))
        encoded = torch.cat((encoded, pad), dim=-1)
    return encoded.to(device=template.device, dtype=template.dtype)


def _relay_payload_to_av_latent(payload, video_vae, audio_vae, template_video, template_audio):
    """把统一续接接点（实际帧数像素 + 音轨）按需转成 AV latent 前缀。

    写端只存像素与波形，不落 AV latent、不做 VAE 往返；这里由读端按本段尺寸和 VAE 编码：
      video -> 接点有几张就编码几张、写进前几个 video token（1 帧 1 个，5 帧 2 个）
      audio -> 末尾 RELAY_AUDIO_T(8) 个 audio token（无音频VAE 或音轨为 None 则 None）
    编码失败返回 (None, None)，由调用方按无前缀继续。
    """
    from fxai_scene_relay import RELAY_AUDIO_T
    frames = payload.get("frames")
    if frames is None or frames.shape[0] == 0 or video_vae is None:
        return None, None
    tail = _resize(frames, template_video.shape[4] * 16,
                   template_video.shape[3] * 16, "disabled")
    try:
        z = video_vae.encode(tail)
        if (z.ndim != 5 or z.shape[0] != template_video.shape[0]
                or z.shape[1] != template_video.shape[1]
                or z.shape[3] != template_video.shape[3]
                or z.shape[4] != template_video.shape[4]
                or z.shape[2] < 1):
            return None, None
        # 接点有几张帧就编码出几个 token，全部原样写进前缀，不截断
        rv = z[:, :, :min(int(z.shape[2]), int(template_video.shape[2])), :, :].to(
            device=template_video.device, dtype=template_video.dtype)
    except Exception as e:
        print("[凤希AI] 续接前缀视频编码失败：%s: %s" % (type(e).__name__, e))
        return None, None

    ra = None
    audio = payload.get("audio")
    if audio_vae is not None and isinstance(audio, dict) and "waveform" in audio:
        try:
            enc = _encode_ref_audio(audio_vae, audio)[0]
            if enc.ndim == 4 and enc.shape[1:-1] == template_audio.shape[1:-1]:
                k = min(RELAY_AUDIO_T, int(enc.shape[-1]))
                ra = enc[..., -k:].to(device=template_audio.device, dtype=template_audio.dtype)
        except Exception as e:
            print("[凤希AI] 续接前缀音频编码失败：%s: %s" % (type(e).__name__, e))
    return rv, ra


def _lock_source_audio(latent, audio_vae, audio):
    """把源音频锁进 AV 潜空间：音频通道替换为源音频，noise_mask 音频部分全 0。"""
    samples = latent["samples"]
    video, template_audio = samples.unbind()
    encoded = _fit_audio_latent(_encode_ref_audio(audio_vae, audio)[0], template_audio)
    masks = latent.get("noise_mask")
    if masks is not None and getattr(masks, "is_nested", False):
        video_mask = tuple(masks.unbind())[0]
    elif isinstance(masks, torch.Tensor):
        video_mask = masks
    else:
        video_mask = torch.ones_like(video)
    audio_mask = torch.zeros_like(encoded)
    latent["samples"] = comfy.nested_tensor.NestedTensor((video, encoded))
    latent["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return latent


class FxAiMiniMaxImageToVideoV2:
    """MiniMax H3 图生视频 V2：提示词 + 首尾帧关键帧 + 参考图/参考视频/外置音频。

    输出正向条件与 AV 联合潜变量（视频[1,24,T,h,w] + 音频[1,32,2,T]）。
    接入外置音频时按 ref_audio 条件注入，提示词里写 <Audio 1> 引用；
    最终音频以源音频为准（外置音频走音频VAE 或用源文件 mux）。

    参考素材顺序与官方 ref2va 一致：图片 -> 视频（音轨的 <Audio j> 排在 <Video k> 之前）
    -> 独立音频。提示词里用 <Picture i> / <Video k> / <Audio j> 引用。

    参考视频（参考视频 / 参考视频音频）是角色替换的关键：它只提供动作、镜头、
    背景和表演，不硬锁原主体，所以模型会在同一机位下把主体换成参考图里的角色。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "提示词": ("STRING", {"forceInput": True}),
                "CLIP模型": ("CLIP",),
                "视频VAE": ("VAE",),
                "宽度": ("INT", {"default": 1344, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
                "高度": ("INT", {"default": 768, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
                "帧数": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17,"tooltip": "24fps 帧数，自动对齐到模型的 17k+5 网格（124≈5秒；训练范围约124-362）"}),
            },
            "optional": {
                "音频VAE": ("VAE",),
                "首帧图片": ("IMAGE",),
                "尾帧图片": ("IMAGE",),
                "外置音频": ("AUDIO",),
                "参考图片列表": ("IMAGE",),
                "参考音频列表": ("LIST",),
                "音频模式": ("COMBO", {
                    "options": ["音色参考", "原音频", "系统生成"],
                    "default": "音色参考",
                    "tooltip": "音色参考=外置音频仅作音色参考，模型生成内容；原音频=外置音频锁进音频通道，输出音频即源音频（唱歌/数字人口播）；系统生成=外置音频不参与，模型自由生成"}),
                # ↓ 新增项一律追加在最后，保证已保存工作流的输入槽位顺序不错位
                "参考视频": ("IMAGE", {
                    "tooltip": "参考视频帧序列（一整段视频的帧批）。送进 <Video 1>，只参考动作/镜头/背景，"
                               "不硬锁原主体 —— 角色替换就靠它。会自动裁到生成帧数并对齐 17k+5 网格"}),
                "参考视频音频": ("AUDIO", {
                    "tooltip": "参考视频的原音轨，配对成 <Audio 1>（标签排在 <Video 1> 之前）"}),
                "接缝首帧": ("IMAGE", {
                    "tooltip": "上一段生成结果的末帧：接了「参考视频」时拼到参考视频最前面作为开场引导帧\n"
                               "（软引导，不钉第 0 帧关键帧、不占 <Picture N> 序号）；\n"
                               "没接「参考视频」时退回旧行为，只作第 0 帧几何锚点（AddGuide）。"}),
                # ↓ 场景续接开关在写端（保存节点）：勾上才按「视频序号+1」写 <段号:03d>.pt，
                # 读端按本段序号找同名 PT + seg 配对，不重复判断。一份像素+音轨按需转成各用途。
                "续接段序号": ("INT", {
                    "default": 0, "min": 0,
                    "tooltip": "当前是第几段（从 0 开始），接循环的「实际索引」。\n"
                               "节点读 fxai/video/scene_relay/<续接段序号:03d>.pt（上一段末尾 5 帧 + 音轨）：\n"
                               "保存节点按「视频序号+1」写同名 PT，如第 1 段写 001.pt、第 2 段写 002.pt。\n"
                               "强度 < 1 时按需用 VAE 编码成 AV latent 写前缀，\n"
                               "强度 = 1 时不做 AV latent 前缀，完全不锁前 5 帧。\n"
                               "接点只有 1 帧时走第 0 帧 K 帧锚，多帧按实际张数编码成 video token 写进 AV latent 前缀。\n"
                               "按段号一对一读写，单独重跑某一段不会覆盖自己下轮要读的接点。\n"
                               "第 0 段前面没段，自然读不到。"}),
                "续接重绘强度": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "仅当强度 < 1 且命中本段对应接点 <续接段序号:03d>.pt 时，才按需 VAE 编码并写续接前缀锁前 5 帧：\n"
                               "0=逐值钉死（严格无缝，但上一段偏色会累积）；\n"
                               "0.5=50% 模型重绘 + 50% 续接帧原值；\n"
                               "1=不读续接 latent 前缀、不锚第 0 帧，完全由模型重绘，仅保留参考角色图软引导。\n"
                               "角色替换建议 1.0（避免逐段锐化累积），接缝有台阶时降到 0.35~0.5。"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("正向条件", "AV潜变量")
    FUNCTION = "run"
    CATEGORY = "凤希AI/MiniMax"

    def run(self, CLIP模型, 视频VAE, 提示词, 宽度, 高度, 帧数,
            音频VAE=None, 首帧图片=None, 尾帧图片=None, 参考图片列表=None, 参考音频列表=None,
            外置音频=None, 音频模式="音色参考", 参考视频=None, 参考视频音频=None,
            接缝首帧=None, 续接段序号=0, 续接重绘强度=0.5):
        latent, frame_count = _empty_av_latent(宽度, 高度, 帧数)
        _t0 = time.perf_counter()
        _marks = []

        def _mark(name):
            _marks.append((name, time.perf_counter()))

        # 场景续接：写端按「视频序号+1」落 <段号:03d>.pt（接点有几张帧就存几张 + 音轨）。
        # 仅当「续接重绘强度 < 1」且命中该接点时才走续接：
        #   接点只有 1 帧 → 走第 0 帧 K 帧锚（恢复以前功能）；
        #   接点多帧 → 按需 VAE 编码写进 AV latent 前缀，noise_mask 按续接重绘强度参与重绘。
        # 强度 == 1 连文件检查都不做。
        prefix_redraw = max(0.0, min(1.0, float(续接重绘强度)))
        relay_latent_used = False
        relay_kframe = None
        if prefix_redraw < 1.0:
            try:
                from fxai_scene_relay import load_relay_payload
                relay_payload = load_relay_payload(int(续接段序号), log=True)
                if relay_payload is not None:
                    relay_frames = relay_payload.get("frames")
                    if relay_frames is not None and int(relay_frames.shape[0]) == 1:
                        relay_kframe = relay_frames[:1, ..., :3]
                        relay_video, relay_audio = None, None
                    else:
                        video_tpl, audio_tpl = latent["samples"].unbind()
                        relay_video, relay_audio = _relay_payload_to_av_latent(
                            relay_payload, 视频VAE, 音频VAE, video_tpl, audio_tpl)
                else:
                    relay_video, relay_audio = None, None
            except Exception as e:
                relay_video, relay_audio = None, None
                print("[凤希AI] 续接接点读取失败：%s: %s" % (type(e).__name__, e))
            if relay_video is not None:
                try:
                    video, audio = latent["samples"].unbind()
                    rv = relay_video.to(device=video.device, dtype=video.dtype)
                    if (rv.shape[0] == video.shape[0] and rv.shape[1] == video.shape[1]
                            and rv.shape[3] == video.shape[3] and rv.shape[4] == video.shape[4]
                            and rv.shape[2] <= video.shape[2]):
                        video[:, :, :rv.shape[2], :, :] = rv
                        video_mask = torch.ones_like(video)
                        # 续接重绘强度：0=逐值钉死，1=完全重绘（此处必 < 1），
                        # 0.5=50% 模型新结果 + 50% 续接帧原值（角色替换下让前缀更快贴合目标角色）
                        video_mask[:, :, :rv.shape[2], :, :] = prefix_redraw
                        if 音频模式 != "原音频" and relay_audio is not None:
                            ra = relay_audio.to(device=audio.device, dtype=audio.dtype)
                            if ra.shape[1:-1] == audio.shape[1:-1] and ra.shape[-1] <= audio.shape[-1]:
                                audio[:, :, :, :ra.shape[-1]] = ra
                                audio_mask = torch.ones_like(audio)
                                audio_mask[:, :, :, :ra.shape[-1]] = 0.0
                            else:
                                audio_mask = torch.ones_like(audio)
                        else:
                            # 原音频模式：音频通道随后由 _lock_source_audio 整段锁为源音频
                            audio_mask = torch.zeros_like(audio)
                        latent["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
                        latent["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
                        relay_latent_used = True
                except Exception as e:
                    print("[凤希AI] 续接前缀写入失败：%s: %s" % (type(e).__name__, e))

        if 音频模式 == "原音频":
            if 音频VAE is None:
                raise ValueError("原音频 模式需连接音频VAE")
            if 外置音频 is None:
                raise ValueError("原音频 模式需连接外置音频")
            latent = _lock_source_audio(latent, 音频VAE, 外置音频)
        elif 音频模式 == "音色参考" and 外置音频 is not None and 音频VAE is None:
            raise ValueError("音色参考 接入外置音频时需连接音频VAE")

        ref_items = []
        ref_blocks = []
        keyframes = []
        ref_images = []
        # keyframes 只由显式的「首帧图片 / 尾帧图片」决定；续接点不再占关键帧位。
        # ref_images（<Picture N> 图片引用）完全不动 —— 首帧/尾帧/参考图的取值规则不变。
        frame0_pos = None
        first = 首帧图片[:1, ..., :3] if 首帧图片 is not None else None
        tail = 尾帧图片[:1, ..., :3] if 尾帧图片 is not None else None
        if first is not None and tail is not None:
            first = _match_first_to_tail(first, tail)
        if first is not None:
            src = first
            img = _prepare_image(first, 宽度, 高度, "disabled")
            frame0_pos = len(keyframes)
            keyframes.append({"resolved_frame_index": 0, "image": img, "image_src": src, "crop": "disabled"})
            ref_images.append(img)
        if tail is not None:
            src = tail
            img = _prepare_image(tail, 宽度, 高度, "center")
            keyframes.append({"resolved_frame_index": frame_count - 1, "image": img, "image_src": src, "crop": "center"})
            ref_images.append(img)
        # 续接文件只有 1 帧时走第 0 帧 K 帧锚：image_src 保留原图供双采二采重编码
        if relay_kframe is not None and frame0_pos is None:
            src = relay_kframe
            img = _prepare_image(src, 宽度, 高度, "disabled")
            frame0_pos = len(keyframes)
            keyframes.append({"resolved_frame_index": 0, "image": img,
                              "image_src": src, "crop": "disabled"})
        if (接缝首帧 is not None and frame0_pos is None and 参考视频 is None
                and not relay_latent_used and relay_kframe is None):
            # 没接参考视频且未命中续接 latent 时的旧单帧接缝：只占第 0 帧，首帧图在时让位给它
            src = 接缝首帧[:1, ..., :3]
            img = _prepare_image(接缝首帧, 宽度, 高度, "disabled")
            frame0_pos = len(keyframes)
            keyframes.append({"resolved_frame_index": 0, "image": img,
                              "image_src": src, "crop": "disabled"})
        if 参考图片列表 is not None:
            ref_list = normalize_images(参考图片列表)
            ref_images += ref_list

        for img in ref_images[:9]:
            h, w = img.shape[1], img.shape[2]
            scale = min(1.0, math.sqrt((宽度 * 高度) / (w * h)))
            if h < 400 or w < 400:
                scale *= 2
            tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            resized = _resize(img[:1], tw, th, "disabled")
            z = 视频VAE.encode(resized)
            ref_items.append({"type": "image", "data": resized})
            ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})

        # 参考视频：顺序必须夹在图片之后、独立音频之前（官方 ref2va 的展示顺序）。
        # 它是角色替换的命门 —— 进 ref_videos 只参考动作/镜头/背景，不硬锁原主体；
        # 改用 AddGuide 把整段锚死的话，模型会直接照抄源视频、身份一点不换。
        if 参考视频 is not None:
            vh, vw = 参考视频.shape[1], 参考视频.shape[2]
            cw, ch = adapt_canvas(vw, vh)
            if vw * vh < cw * ch:
                # 小素材不放大，按原始尺寸取整到 32
                cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            frames = _resize(参考视频, cw, ch, "disabled")
            # 接缝首帧拼到参考视频最前面作开场软引导：不进 keyframes 硬锚第 0 帧，
            # 也不占 <Picture N> 序号；已命中续接前缀或 K 帧锚时不再拼，避免重复插帧。
            if 接缝首帧 is not None and not relay_latent_used and relay_kframe is None:
                seam = _resize(接缝首帧[:1, ..., :3], cw, ch, "disabled")
                frames = torch.cat((seam, frames), dim=0)
                print("[凤希AI] 已拼入接缝首帧")
            # 参考视频不能比要生成的片子还长
            if frames.shape[0] > frame_count:
                frames = frames[:frame_count]
            n = frames.shape[0]
            if n < 5:
                raise ValueError("参考视频至少需要 5 帧（24fps 下约 0.2 秒）")
            while n % 17 != 5:
                n -= 1
            frames = frames[:n]

            has_sound = 参考视频音频 is not None and 音频VAE is not None
            if has_sound:
                # 视频音轨单独占一个 <Audio j>，标签排在 <Video k> 之前
                ref_items.append({"type": "audio"})
            # 文本编码器按 2fps 看视频，带时间戳
            sample_idx = list(range(0, frames.shape[0], FPS // 2))
            if not _NO_TEXT_VIDEO:
                ref_items.append({
                    "type": "video",
                    "data": frames[sample_idx],
                    "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                })

            z = 视频VAE.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if has_sound:
                audio_latent, ref_audio_t = _encode_ref_audio(音频VAE, 参考视频音频)
            ref_blocks.append({
                "kind": "video_audio" if ref_audio_t else "video",
                "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent,
            })
            _mark("参考视频VAE编码(%d帧)" % frames.shape[0])

        # 参考音频：合并处理（外置音频放最前，再追加参考音频列表），逐个编码成独立 <Audio j> 参考，最多 3 段
        # 系统生成 模式下外置音频不参与；音色参考/原音频 才作为参考条件
        ref_audios = []
        if 外置音频 is not None and 音频模式 != "系统生成" and 外置音频.get("waveform", None) is not None and 外置音频["waveform"].shape[-1] > 0:
            ref_audios.append(外置音频)
        for audio in (参考音频列表 or []):
            if isinstance(audio, dict) and "waveform" in audio and audio["waveform"].shape[-1] > 0:
                ref_audios.append(audio)
        if ref_audios:
            if 音频VAE is None:
                raise ValueError("接入参考音频时需连接音频VAE")
            _, template_audio = latent["samples"].unbind()
            for i, audio in enumerate(ref_audios[:3]):
                audio_latent, ref_audio_t = _encode_ref_audio(音频VAE, audio)
                # 原音频 模式：外置音频 fit 到目标音频时长（整段锁进音频通道）。
                # 音色参考 模式：参考保持原始长度（官方独立 ref_audio 同款），
                # 不拉伸/补零——零 latent 不在分布内，全长对齐还会诱发模型
                # 跟读参考内容而不是只取音色；超过 VOICE_REF_MAX_SECONDS 截断。
                if i == 0 and 音频模式 == "原音频":
                    audio_latent = _fit_audio_latent(audio_latent, template_audio)
                    ref_audio_t = int(audio_latent.shape[-1])
                elif i == 0 and 音频模式 == "音色参考" and ref_audio_t > VOICE_REF_MAX_T:
                    audio_latent = audio_latent[..., :VOICE_REF_MAX_T]
                    ref_audio_t = VOICE_REF_MAX_T
                ref_items.append({"type": "audio"})
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

        _validate_media_tags(提示词, ref_items, ignore_video=_NO_TEXT_VIDEO)
        cache_key = (提示词, _ref_items_digest(ref_items))
        cached = _TEXT_CACHE.get(cache_key)
        if cached is not None and cached[0] is CLIP模型:
            cond = cached[1]
            _mark("文本编码(命中缓存)")
        else:
            tokens = CLIP模型.tokenize(提示词, minimax_ref_items=ref_items)
            cond = CLIP模型.encode_from_tokens_scheduled(tokens)
            if len(_TEXT_CACHE) >= _TEXT_CACHE_MAX:
                _TEXT_CACHE.pop(next(iter(_TEXT_CACHE)))
            _TEXT_CACHE[cache_key] = (CLIP模型, cond)
            _mark("文本编码")

        if keyframes:
            for kf in keyframes:
                if "image" in kf:
                    kf["latent"] = 视频VAE.encode(kf["image"])
                # 多帧引导帧在构造时已编码，且带 image_src 供二采重编码用
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes, "minimax_frame_count": frame_count})
            _mark("关键帧VAE编码(%d张)" % len(keyframes))
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
            _mark("组装条件")

        if _marks:
            parts, prev = [], _t0
            for name, t in _marks:
                parts.append("%s %.1fs" % (name, t - prev))
                prev = t
            print("[凤希AI] %d 帧 条件构建耗时：%s | 合计 %.1fs"
                  % (frame_count, " + ".join(parts), time.perf_counter() - _t0))

        return (cond, latent)


class FxAiMiniMaxResampleCond:
    """放大后二采：用未缩小的原图按 AV 潜变量实际宽高重编码关键帧。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "正向条件": ("CONDITIONING",),
                "视频VAE": ("VAE",),
                "AV潜变量": ("LATENT",),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("二采正向条件",)
    FUNCTION = "run"
    CATEGORY = "凤希AI/MiniMax"

    def run(self, 正向条件, 视频VAE, AV潜变量):
        samples = AV潜变量["samples"]
        video = samples.tensors[0] if getattr(samples, "is_nested", False) else samples
        if video.ndim != 5:
            raise ValueError("二采条件需要 MiniMax H3 的 5D 视频潜变量")
        th = int(video.shape[3]) * 16
        tw = int(video.shape[4]) * 16

        c = []
        for t in 正向条件:
            n = [t[0], t[1].copy()]
            keyframes = n[1].get("minimax_keyframes")
            if keyframes:
                rebuilt = []
                for kf in keyframes:
                    kf = dict(kf)
                    img = kf.get("image_src", kf.get("image"))
                    if img is not None:
                        crop = kf.get("crop", "disabled")
                        if img.shape[1] != th or img.shape[2] != tw:
                            img = _resize(img, tw, th, crop)
                        kf["latent"] = 视频VAE.encode(img)
                    rebuilt.append(kf)
                n[1]["minimax_keyframes"] = rebuilt
            c.append(n)
        return (c,)