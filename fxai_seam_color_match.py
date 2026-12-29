# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 接缝色彩对齐：按生成片自身同镜头段的灰阶/色温/对比度/饱和度梯度自校正，
# 不引源片（换人/换画风时源片统计会把画面染偏、压平层次）。
# 4×4 分区统计 + 平滑插值逐位置施加，开头锚帧与末尾帧色差超容差才校正，
# 既拉齐整体灰阶，也能单独修掉局部肤色红移。
# 核心算法统一在 fxai_color_calibrate，本节点只负责接线与业务参数。
#
# 顺序：VAEDecode → 本节点（整段一次性自校色）→ 保存节点（落盘 mp4）
#       保存节点同时用校色后的末尾 5 帧重编码回写 AV latent 接点，
#       下一段冻结前缀与落盘像素同源，误差不累积、接缝不跳色。

import fxai_color_calibrate


class FxAiSeamColorMatch:
    CATEGORY = "凤希AI/视频"
    FUNCTION = "run"

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图片序列",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片序列": ("IMAGE", {
                    "tooltip": "本段解码+裁剪之后的帧序列，整段一次性校色。"}),
            },
            "optional": {
                "最大偏移": ("FLOAT", {
                    "default": 12.0, "min": 0.0, "max": 40.0, "step": 0.5,
                    "tooltip": "逐通道偏移上限（灰阶 0-255），防止闪白/黑场把整段带偏。\n"
                               "填 0 等于关闭本节点。"}),
                "视频序号": ("INT", {
                    "default": -1, "min": -1,
                    "tooltip": "场景续接时读本段对应接点 <视频序号:03d>.pt 的 overlap_frames（按 seg 配对），\n"
                               "跳过开头冻结前缀（默认 5 帧），只校新生成部分。\n"
                               "接「循环开始」的「实际索引」，与保存节点同号。\n"
                               "-1 或无 PT 时不跳过。"}),
                "匹配对比度": ("BOOLEAN", {
                    "default": True,
                    "label_on": "全参数", "label_off": "仅平移",
                    "tooltip": "全参数（默认）：同镜头段内按 4×4 分区对齐开头锚帧的灰阶/色温/色调/对比度/饱和度，\n"
                               "双向限幅 + 空间/时间平滑，近黑近白场自动收敛，一套公式适配所有。\n"
                               "仅平移：只对齐逐通道均值（灰阶/色温/色调）。"}),
                "匹配强度": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1.0 = 完全对齐同镜头基准；调低保留一点生成段原本的氛围。\n"
                               "填 0 等于关闭本节点。"}),
                "平滑帧数": ("INT", {
                    "default": 9, "min": 1, "max": 61, "step": 2,
                    "tooltip": "逐帧增益/偏移的时间平滑窗口，越大越顺滑、越不闪。"}),
            },
        }

    def run(self, 图片序列, 最大偏移=12.0, 视频序号=-1,
            匹配对比度=True, 匹配强度=1.0, 平滑帧数=9):
        if 图片序列 is None or 图片序列.shape[0] == 0:
            return (图片序列,)

        skip = fxai_color_calibrate.overlap_frames(视频序号)
        out = fxai_color_calibrate.calibrate_self_sequence(
            图片序列, 最大偏移=最大偏移, 匹配对比度=匹配对比度,
            匹配强度=匹配强度, 平滑窗口=平滑帧数, 跳过前帧=skip,
        )
        return (out,)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
