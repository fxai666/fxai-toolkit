# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 视频分段器V1：和「音频分段器V2」同一套面板逻辑，区别是音频按采样点切、
# 视频按帧切。这里只算分段，不解码画面——输出视频路径 + 每段时长列表，
# 交给「视频分段加载」按索引逐段读，避免把整条视频塞进内存。
#
# 输出时长（秒）而不是帧数：下游「生成控制器」和 MiniMax 生成节点都按时长驱动，
# 帧数列表接上去会被当成秒数用，整条链路对不上。
#
# 视频文件用 input 目录下的相对路径（子目录/文件名），和音频分段器一致，
# 这样工作流换机器、走 API 调用都不用关心服务器上的物理路径。

import datetime

from fxai_video_utils import (
    H3_RELAY_FRAMES,
    align_down_h3,
    align_down_ltx,
    build_frame_segments,
    decode_audio_range,
    format_fps,
    format_time,
    list_input_video_files,
    parse_keyframe_list,
    probe_video,
    rel_video_path,
    resolve_tail_merge_seconds,
    resolve_video_path,
    round_half_up,
    segment_frames,
)

INFO_MAX_LINES = 60
DURATION_DECIMALS = 5


def _step_detail(avg_dur, fps, model, step, 分段续接=False):
    """把「填的秒数」到「实际每段帧数」的换算过程写清楚。

    三种模型的对齐规则不一样，光看结果（比如填 10 秒却切成 226 帧）
    会以为算错了，所以中间步骤一并输出。
    """
    name = str(model or "").strip().lower()
    if name in ("minimax", "minimax h3", "h3"):
        raw = round_half_up(avg_dur * fps)
        if 分段续接:
            return (f"  换算：{avg_dur:.2f} 秒 × {format_fps(fps)}fps = {raw} 帧"
                    f" → 按 17k 对齐推进 {step} 帧/段（{step / fps:.3f} 秒），"
                    f"首段固定 17k+5 = {step + H3_RELAY_FRAMES} 帧"
                    f"（{(step + H3_RELAY_FRAMES) / fps:.3f} 秒）全量落盘、末尾 {H3_RELAY_FRAMES} 帧传下一段，"
                    f"其余各段按 17k = {step} 帧落盘；"
                    f"取帧端按 PT 实际张数向前取、凑成 17k+5 窗口，保存裁前同样张数回到 17k")
        return (f"  换算：{avg_dur:.2f} 秒 × {format_fps(fps)}fps = {raw} 帧"
                f" → 17k+5 向下对齐 {step} 帧/段（生成 {step} 帧，保存按 {format_fps(fps)}fps"
                f" → {step / fps:.3f} 秒）")
    if name == "ltx":
        raw = round_half_up(avg_dur * fps)
        return (f"  换算：{avg_dur:.2f} 秒 × {format_fps(fps)}fps = {raw} 帧"
                f" → 8k+1 向下对齐 {align_down_ltx(raw)} 帧/段"
                f"（{step / fps:.3f} 秒）")
    return (f"  换算：{avg_dur:.2f} 秒 × {format_fps(fps)}fps = {step} 帧/段"
            f"（{step / fps:.3f} 秒，四舍五入到帧，不做对齐）")


def frames_to_durations(segments, fps):
    """[(起始帧, 帧数)] → 每段秒数。

    小数位取 5 位：加载器按 round(秒 × 源帧率) 还原帧数，30fps 下 226 帧
    写成 7.53333 秒，乘回去 225.9999 再取整还是 226，不会逐段漂。
    """
    return [round(count / fps, DURATION_DECIMALS) for _start, count in segments]



class FxAiVideoSegmenterV1:
    CATEGORY = "凤希AI/视频"
    FUNCTION = "split_segments"

    RETURN_TYPES = ("STRING", "LIST", "INT", "INT", "STRING", "AUDIO", "INT", "INT", "INT", "BOOLEAN")
    RETURN_NAMES = ("视频路径", "分段时长列表", "分段总数", "帧率", "分段信息", "音频", "起始帧",
                    "原始宽度", "原始高度", "分段续接")

    @classmethod
    def INPUT_TYPES(cls):
        files = list_input_video_files() or [""]
        return {
            "required": {
                "视频文件": (files, {
                    "default": files[0],
                    "tooltip": "input 目录下的相对路径（子目录/文件名）。\n"
                               "面板上点「选择视频」直接挑，不用手打。\n"
                               "走 API 调用时传同样的相对路径即可，不用知道服务器物理路径。"}),
                "关键帧JSON": ("STRING", {"default": "[]", "multiline": False}),
                "跳过初始段": ("BOOLEAN", {"default": False}),
                "包含尾部段": ("BOOLEAN", {"default": True}),
                "是否平均分段": ("BOOLEAN", {"default": True}),
                "平均分段时长": ("FLOAT", {
                    "default": 10.00, "step": 0.01, "round": 0.01,
                    "tooltip": "每段多少秒。不改总耗时（总算力只看总帧数 × 分辨率），\n"
                               "只影响：首片出得多快、峰值内存、崩了丢多少。\n"
                               "段边界变多：段间硬拼可能跳变，人脸精修滞回也会在边界重置。\n"
                               "等得难受就调 5 秒；要最少接缝、内存够就留 10 秒。"}),
                "目标模型": (["标准", "LTX", "MiniMax"], {
                    "default": "标准",
                    "tooltip": "只决定段长怎么对齐到帧，不管末段合并。\n"
                               "标准    平均分段时长 × 帧率，四舍五入到帧，段与段首尾相接。\n"
                               "LTX     向下对齐到 8k+1（LTX latent 步长 8）。\n"
                               "MiniMax 直接把源视频帧数向下对齐到 17k+5，生成与保存按同一帧数一一对应。\n"
                               "都落在帧号上，循环切完不漏帧、不重复。"}),
            },
            # 可选控件，缺省走 split_segments 的默认值
            "optional": {
                "末段合并秒数": ("FLOAT", {
                    "default": -1.00, "step": 0.01, "round": 0.01, "min": -1.0, "max": 120.0,
                    "tooltip": "末段短于这个秒数就并入前一段。\n"
                               "-1  自动：平均分段时长超过 10 秒按 5 秒，否则按 3 秒。\n"
                               " 0  不合并：末段剩多少算多少。\n"
                               ">0  按填的秒数。"}),
                # ↓ 分段续接开关
                "分段续接": ("BOOLEAN", {
                    "default": False,
                    "label_on": "启用", "label_off": "关闭",
                    "tooltip": "MiniMax 专用开关：关闭 = 普通分段（17k+5 对齐）。\n"
                               "启用 = 开启分段续接，公式固定：\n"
                               "推进步长 = 17k；首段 = 17k+5（固定 5 帧 = 2 个 video latent token）\n"
                               "全量落盘，末尾 5 帧写进下一段的续接接点 <视频序号+1:03d>.pt；其余各段按 17k 落盘。\n"
                               "「分段时长列表」输出的就是这份落盘数组；取帧端对第 2 段起按\n"
                               "本段接点 <视频序号:03d>.pt 的 overlap_frames 实际张数向前取，凑成 17k+5\n"
                               "生成窗口，保存裁前同样张数回到 17k。PT 由各模型独立的保存节点\n"
                               "写出，取帧端不接任何模型的过渡帧数控件。\n"
                               "末段合并照旧按「末段合并秒数」执行，不额外截断尾部。\n"
                               "同名「分段续接」布尔输出可直接接各模型独立保存节点的「场景续接」。"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, 视频文件="", 关键帧JSON="[]", **_kwargs):
        try:
            if 视频文件:
                resolve_video_path(视频文件)
            parse_keyframe_list(关键帧JSON)
            return True
        except Exception as e:
            return str(e)

    def split_segments(self, 视频文件, 关键帧JSON="[]", 跳过初始段=False, 包含尾部段=True,
                       是否平均分段=True, 平均分段时长=10.0, 目标模型="标准", 末段合并秒数=-1.0,
                       分段续接=False):
        path = resolve_video_path(视频文件)
        info = probe_video(path)
        fps = info["fps"]

        segments = build_frame_segments(
            info["frames"], fps, parse_keyframe_list(关键帧JSON),
            跳过初始段, 包含尾部段, 是否平均分段, 平均分段时长, 目标模型, 末段合并秒数,
            分段续接,
        )
        durations = frames_to_durations(segments, fps)

        # 掐头去尾之后的整条音轨：起点取第一段的起始帧，长度取到最后一段的尾帧。
        # 跳过初始段 / 不含尾部段时，这两头已经跟着缩掉了，下游拿到的就是
        # 真正会被切成段的那段声音，不用自己再算偏移。
        #
        # span_start 同时作为「起始帧」输出：加载器只知道每段多长，
        # 不告诉它从哪一帧起算，掐过头就会从视频第 0 帧切起，画面整体错位。
        span_start = segments[0][0]
        span_frames = segments[-1][0] + segments[-1][1] - span_start
        audio = decode_audio_range(path, span_start, span_frames, fps)

        step = segment_frames(平均分段时长, fps, 目标模型, 分段续接) if 是否平均分段 else 0
        relay_on = bool(分段续接) and str(目标模型 or "").strip().lower() in ("minimax", "minimax h3", "h3")
        head = (f"{len(segments)} 段 · {info['width']}x{info['height']} @ {format_fps(fps)}fps · "
                f"{info['frames']} 帧 · 目标模型 {目标模型}")
        if relay_on:
            head += (f" · 分段续接（首段 {step + H3_RELAY_FRAMES} 帧 = 17k+5 全量落盘，"
                     f"其余每段 {step} 帧 = 17k）")
        if step:
            if relay_on:
                head += (f" · 首段 {step + H3_RELAY_FRAMES} 帧（{(step + H3_RELAY_FRAMES) / fps:.3f} 秒），"
                         f"其余 {step} 帧/段（{step / fps:.3f} 秒）")
            else:
                head += f" · 每段 {step} 帧（{step / fps:.3f} 秒）"
            head += "\n" + _step_detail(平均分段时长, fps, 目标模型, step, 分段续接)
        # 末段合并口径写出来：填 0 却没生效，是这里最容易误会的地方
        tail_seconds = resolve_tail_merge_seconds(平均分段时长, 目标模型, 末段合并秒数)
        try:
            tail_raw = float(末段合并秒数)
        except (TypeError, ValueError):
            tail_raw = -1.0
        if 是否平均分段:
            if tail_seconds > 0:
                auto = "（自动）" if tail_raw < 0 else ""
                head += f"\n末段合并：≤ {tail_seconds:.2f} 秒并入前一段{auto}"
            else:
                head += "\n末段合并：不合并，末段剩多少算多少"
        head += (f"\n音轨：帧 {span_start}~{span_start + span_frames - 1}"
                 f"（{span_frames} 帧 / {span_frames / fps:.3f} 秒）"
                 if audio is not None else "\n音轨：这个视频没有音频流")

        lines = [head]
        for index, (start, count) in enumerate(segments[:INFO_MAX_LINES]):
            note = ""
            if relay_on:
                note = (" · 17k+5 全量落盘，末尾 %d 帧传下一段" % H3_RELAY_FRAMES if index == 0
                        else (" · 末段已合并，向前取 %d 帧与上段同源" % H3_RELAY_FRAMES if count != step
                              else " · 向前取 %d 帧与上段同源，落盘 17k" % H3_RELAY_FRAMES))
            lines.append(
                f"第{index + 1}段  帧 {start}~{start + count - 1}（{count} 帧 / "
                f"{durations[index]:.3f} 秒{note}）"
                f"  {format_time(start / fps)} → {format_time((start + count) / fps)}"
            )
        if len(segments) > INFO_MAX_LINES:
            lines.append(f"…… 还有 {len(segments) - INFO_MAX_LINES} 段未列出")

        print(f"✅ [凤希AI] {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
              f"视频分段：{len(segments)} 段 / {info['frames']} 帧 / {目标模型}"
              + (f" / 分段续接（首段 17k+5 = {step + H3_RELAY_FRAMES} 帧全量，其余 17k = {step} 帧/段）"
                 if relay_on else ""))
        # 帧率按整数往外给：下游保存节点、控制器都按整数帧率走，
        # 源素材真有 23.976 这种也四舍五入成 24（分段计算内部仍用真实值）
        return (rel_video_path(path), durations, len(segments), int(round(fps)),
                "\n".join(lines), audio, span_start,
                int(info["width"]), int(info["height"]), relay_on)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
