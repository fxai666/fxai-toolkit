# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 视频分段加载：对应「MiniMax音频分段加载」的视频版。
# 分段器只给路径和每段时长，这里按「当前索引」把前面各段时长累加成帧数，
# 只解码这一段——整条视频不进内存。
#
# 音频是同一段画面的音轨，用同一套帧号换算切，配音不会错位。

import datetime

from fxai_task_store import broadcast

from fxai_video_utils import (
    decode_audio_range,
    decode_frame_range,
    probe_video,
    resolve_video_path,
    round_half_up,
)

# 单段超过这个秒数基本可以断定上游传的是帧数，不是时长
MAX_SEGMENT_SECONDS = 600.0


class FxAiVideoSegmentLoad:
    CATEGORY = "凤希AI/视频"
    FUNCTION = "load_segment"

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("视频帧", "音频", "本段帧数")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "视频路径": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "接「视频分段器V1」输出的视频路径（input 下的相对路径），\n"
                               "也可以手填完整路径或相对路径。"}),
                "分段时长列表": ("LIST", {"forceInput": True}),
                "当前索引": ("INT", {"default": 0, "min": 0,
                    "tooltip": "第几段，从 0 开始。接循环控制器逐次递增。"}),
                "起始帧": ("INT", {"default": 0, "min": 0,
                    "tooltip": "分段器掐头后的起点帧，接「视频分段器V1」的「起始帧」。\n"
                               "没掐头就是 0。不接这个，跳过初始段之后画面会从第 0 帧切起。"}),
            },
        }

    def load_segment(self, 视频路径, 分段时长列表, 当前索引=0, 起始帧=0):
        path = resolve_video_path(视频路径)
        durations = [float(value) for value in 分段时长列表]
        total = len(durations)
        if total == 0:
            raise ValueError("分段时长列表是空的，检查「视频分段器V1」有没有算出分段")
        if max(durations) > MAX_SEGMENT_SECONDS:
            raise ValueError(
                f"分段时长列表疑似传入了帧数而不是秒数（最大一段 {max(durations):.0f} > "
                f"{MAX_SEGMENT_SECONDS:.0f} 秒）。请接「视频分段器V1」的「分段时长列表」。")

        index = int(当前索引)
        if index < 0 or index >= total:
            raise ValueError(f"当前索引 {index} 超出范围：共 {total} 段，有效 0 ~ {total - 1}")

        info = probe_video(path)
        fps = info["fps"]
        # 和分段器同一套取整（四舍五入到帧），秒 → 帧来回一趟不丢帧
        counts = [max(1, round_half_up(value * fps)) for value in durations]
        # 落盘起点 = 掐头偏移 + 前面各段落盘长度（分段器输出的就是落盘数组）
        start_frame = max(0, int(起始帧)) + sum(counts[:index])
        start_frame = min(start_frame, max(0, info["frames"] - 1))

        # 场景续接（模型无关）：第 2 段起向前取多少帧，完全以统一接点
        # scene_relay/<视频序号:03d>.pt 里 overlap_frames 实际张数为准（按 seg 配对），
        # relay_overlap_frames(index) 与保存节点裁前读同一份文件、同一个字段。
        # 首段 / 续接断开没有 PT 时一帧不向前取，直接按分段器给的本段帧数取
        # （首段 17k+5 全量落盘）。这里不接任何模型的过渡帧数控件，也不做兜底。
        try:
            from fxai_scene_relay import relay_overlap_frames
            pt_overlap = relay_overlap_frames(index)
        except Exception as e:
            print(f"[凤希AI] 续接帧数读取失败：{type(e).__name__}: {e}")
            pt_overlap = 0
        overlap = max(0, int(pt_overlap))
        take_start = max(0, start_frame - overlap)
        # 末段可能被四舍五入顶出去，不超过视频实际帧数
        take = max(1, min(counts[index] + overlap, info["frames"] - take_start))
        if overlap > 0 and take < counts[index] + overlap:
            print(f"[凤希AI] 第 {index + 1} 段源视频不足，只取 {take} 帧")

        print(f"✅ [凤希AI] {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
              f"加载第 {index + 1}/{total} 段视频，本场景 {durations[index]:g} 秒")

        frames = decode_frame_range(path, take_start, take, fps, info["width"], info["height"])
        audio = decode_audio_range(path, take_start, take, fps)
        actual = int(frames.shape[0])
        if actual != take:
            print(f"[凤希AI] 第 {index + 1} 段计划 {take} 帧，实际解出 {actual} 帧")

        broadcast("scene_executing", {
            "current": index + 1,
            "total": total,
            "duration": durations[index],
            "frames": actual,
            "message": f"开始渲染第 {index + 1}/{total} 个场景，本场景 {durations[index]:g} 秒",
        })

        return (frames, audio, actual)
