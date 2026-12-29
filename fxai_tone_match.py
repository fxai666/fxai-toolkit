# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 影调对齐：把生成段的影调拉回到源片的水准。
# 两种模式：
#   - 增益 / 偏移：只采背景区，把背景亮度拉回源片（旧口径，不引源片整体统计）
#   - 整段对齐：接原片同位帧，按全帧整体亮度/对比度/饱和度/色偏逐帧一对一恢复，
#     核心算法在 fxai_color_calibrate.calibrate_global_tone，本节点只负责接线与业务参数
#
# 一个固定校正量就够：角色替换后整片背景是被均匀压低的，不是暗角，
# 也不随时间漂移，所以不逐帧自适应，也不会抖。
#
# 不走提示词：文本编码器读不懂「不要变暗」这类否定，影调只能靠后处理。
#
# 不复用「接缝色彩对齐」：那个按整帧均值算，会被人物服装主导；
# 这里只采样背景区，用中位数抵住一两个角被人物侵占。
#
# 增益限制在 [0.7, 1.4]：超出说明采样不可靠（暗背景、闪白、构图突变），
# 本段跳过、画面不动 —— 宁可少调一段，也不把整段压成灰雾。
#
# 采样区怎么选：
#   八方位 —— 默认。3×3 网格去掉中心（中心是人物），8 块一起估，最稳
#   四角   —— 4 个角块。能扛住 1~2 个角被人物侵占
#   上部   —— 只有上两角。及地长裙/阔腿裤挡满下半幅时用这个最稳
#   边缘带 —— 上下左右四条边带的中位数，适合人物占满左右的镜头
#   全图   —— 只在整帧都是空镜时用，有人物时会被服装带偏

import torch

# 增益的合理区间：正常漂移远小于这个范围，超出去说明采样不可靠
# （暗背景、闪白、构图突变），宁可不调
GAIN_MIN, GAIN_MAX = 0.7, 1.4


def _patch_means(gray, region, k):
    """gray: [H, W] float32 → 该区域各采样块的平均亮度（0-1）列表。"""
    h, w = gray.shape
    if region == "全图":
        return [gray.mean()]

    kk = min(k, h // 2, w // 2)
    if region == "八方位":
        # 3×3 网格去掉正中那块：中间一定是人物，采进来会被服装主导
        b = min(k, h // 3, w // 3)
        cy, cx = h // 2, w // 2
        half = b // 2
        blocks = [
            gray[:b, :b],
            gray[:b, cx - half:cx + half],
            gray[:b, w - b:],
            gray[cy - half:cy + half, :b],
            gray[cy - half:cy + half, w - b:],
            gray[h - b:, :b],
            gray[h - b:, cx - half:cx + half],
            gray[h - b:, w - b:],
        ]
        return [blk.mean() for blk in blocks]

    tl = gray[:kk, :kk].mean()
    tr = gray[:kk, w - kk:].mean()
    bl = gray[h - kk:, :kk].mean()
    br = gray[h - kk:, w - kk:].mean()
    if region == "四角":
        return [tl, tr, bl, br]
    if region == "上部":
        return [tl, tr]
    # 边缘带
    top = gray[:kk, :].mean()
    bot = gray[h - kk:, :].mean()
    if h > 2 * kk:
        left = gray[kk:h - kk, :kk].mean()
        right = gray[kk:h - kk, w - kk:].mean()
    else:
        left = gray[:, :kk].mean()
        right = gray[:, w - kk:].mean()
    return [top, bot, left, right]


def _luma(img):
    """img: [H, W, 3] → [H, W] 亮度，系数与量测脚本一致。"""
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2.0


def _robust(vals):
    """剔掉最离群的一个采样块，剩下取平均。

    为什么不直接取中位数：四个角的绝对亮度差得很远，「比值的中位数」和
    「均值的比值」不是一回事 —— 中位数会让暗角占更大权重，算出的增益偏大。
    为什么不直接取平均：及地长裙会伸进下两角，把背景采样变成衣服采样，
    平均会被拉高，真正的背景角就欠校正。

    折中：先按中位数找出最离群的那块丢掉，剩下的取平均 ——
    既保住均值的无偏性，又能扛住 1 个角被人物侵占。
    """
    if len(vals) <= 2:
        return sum(vals) / len(vals) if vals else 0.0
    med = _median(vals)
    if len(vals) == 3:
        return med
    worst = max(range(len(vals)), key=lambda i: abs(vals[i] - med))
    rest = [v for i, v in enumerate(vals) if i != worst]
    return sum(rest) / len(rest)


def _smooth(vals, win):
    """一维移动平均（边界用可用窗口），压掉逐帧估计的抖动。"""
    n = len(vals)
    if win <= 1 or n < 3:
        return vals
    half = max(1, win // 2)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


class FxAiToneMatch:
    CATEGORY = "凤希AI/视频"
    FUNCTION = "run"

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("图片序列",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "图片序列": ("IMAGE", {
                    "tooltip": "生成出来的帧序列（解码、裁剪之后）。"}),
                "方式": (["增益", "偏移", "不启用", "整段对齐"], {
                    "default": "增益",
                    "tooltip": "增益：整帧乘一个系数。黑位基本不动（P1 5.4→6.1），\n"
                               "高光恢复得多，最适合「发闷」这种观感。默认。\n"
                               "偏移：整帧加一个固定灰阶差。对比度绝对不变，\n"
                               "但会把黑蕾丝/黑皮裤一起抬亮（P1 5.4→14.9）而发灰。\n"
                               "整段对齐：按参考序列逐帧一对一，把整段画面的亮度/对比度/\n"
                               "          饱和度/色偏（含红绿偏高）恢复到原片同位帧水准；\n"
                               "          只解全帧整体统计量，不动人物和画面内容。\n"
                               "不启用：原样透传，不采任何样、不改任何像素。\n"
                               "        排查画面问题时先用它排除本节点的嫌疑。"}),
                "采样区": (["八方位", "四角", "上部", "边缘带", "全图"], {
                    "default": "八方位",
                    "tooltip": "拿哪块区域估背景亮度。\n"
                               "八方位  3×3 网格去掉中心，8 块一起估。默认，最稳。\n"
                               "四角    4 个角块，能扛 1~2 个角被人物侵占。\n"
                               "上部    只有上两角，长裙/阔腿裤挡满下半幅时用。\n"
                               "边缘带  上下左右四条边带，人物占满左右时用。\n"
                               "全图    只在空镜用，有人物会被服装带偏。\n"
                               "背景全黑（舞台、夜景）时四角/八方位会采到噪声，改「上部」再试。"}),
                "强度": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "校正量乘这个系数。填 0 等于关闭本节点。"}),
                "最大调整": ("FLOAT", {
                    "default": 20.0, "min": 0.0, "max": 40.0, "step": 0.5,
                    "tooltip": "单位是灰阶（0-255）。校正量超过这个值就按上限截断，\n"
                               "防止参考段是闪白/黑场时把整段带偏。"}),
                "逐帧": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "关：整段用同一个校正量（暗化不随时间漂移，推荐关）。\n"
                               "开：逐帧各自估计，再按「平滑帧数」做移动平均。\n"
                               "开销差别很小。"}),
                "平滑帧数": ("INT", {
                    "default": 15, "min": 1, "max": 121, "step": 2,
                    "tooltip": "只在「逐帧」开启时生效。窗口越大越稳、越不容易闪。"}),
            },
            "optional": {
                "参考序列": ("IMAGE", {
                    "tooltip": "外参考对应帧（同一段、逐帧对齐）。\n"
                               "「增益 / 偏移」模式：仅同画风时接，换人/换画风勿接源片；\n"
                               "「整段对齐」模式：接原片同位帧，按全帧整体亮度/对比度/\n"
                               "  饱和度/色偏恢复色阶，不改人物与画面内容。\n"
                               "不接就原样透传。"}),
                "视频序号": ("INT", {
                    "default": -1, "min": -1,
                    "tooltip": "场景续接时读本段对应接点 <视频序号:03d>.pt 的 overlap_frames（按 seg 配对），\n"
                               "跳过开头冻结前缀（默认 5 帧），只校正新生成部分。\n"
                               "接「循环开始」的「实际索引」，与保存节点同号。\n"
                               "-1 或无 PT 时不跳过。"}),
                "最大偏移": ("FLOAT", {
                    "default": 128.0, "min": 0.0, "max": 255.0, "step": 0.5,
                    "tooltip": "仅「整段对齐」生效：逐通道 RGB 均值平移上限（灰阶 0-255），\n"
                               "默认 128 灰阶可覆盖实测 +45.8 亮度差与红绿偏高。\n"
                               "填 0 等于关闭整段对齐。"}),
                "尾部渐出帧数": ("INT", {
                    "default": 8, "min": 0, "max": 60, "step": 1,
                    "tooltip": "仅「整段对齐」且参考序列比生成段短时生效：\n"
                               "对齐区末尾这几帧把校正强度线性降到 0，\n"
                               "与后面保持原样的帧平滑衔接，不出现硬跳。\n"
                               "填 0 = 不渐出，对齐区满额、其后直接保持原样。"}),
            },
        }

    def run(self, 图片序列, 方式="增益", 采样区="八方位", 强度=1.0,
            最大调整=20.0, 逐帧=False, 平滑帧数=15, 参考序列=None, 视频序号=-1,
            最大偏移=128.0, 尾部渐出帧数=8):
        if 方式 == "不启用":
            print("[凤希AI] 影调：未启用，原样透传")
            return (图片序列,)
        if 图片序列 is None or 图片序列.shape[0] == 0:
            return (图片序列,)
        if 参考序列 is None or 参考序列.shape[0] == 0:
            print("[凤希AI] 影调：没接参考序列，原样透传")
            return (图片序列,)

        import fxai_color_calibrate
        s = float(强度 or 0.0)
        # AV latent 续接：开头 overlap 帧是上一段末尾的冻结前缀（不该动），
        # 按 PT 实际帧数跳过，只校正新生成部分；参考序列同步取对应帧。
        skip = max(0, min(fxai_color_calibrate.overlap_frames(视频序号),
                          图片序列.shape[0] - 1))

        if 方式 == "整段对齐":
            if s <= 0.0 or float(最大偏移 or 0.0) <= 0.0:
                return (图片序列,)
            out = fxai_color_calibrate.calibrate_global_tone(
                图片序列[skip:], 参考序列[skip:], 匹配强度=s,
                最大偏移=最大偏移, 整组门禁=False,
                尾部渐出帧数=尾部渐出帧数, 打印日志=True)
            if skip > 0:
                full = 图片序列.clone()
                full[skip:] = out
                out = full
            return (out,)

        limit = float(最大调整 or 0.0) / 255.0
        if s <= 0.0 or limit <= 0.0:
            return (图片序列,)
        if skip > 0:
            print("[凤希AI] 影调：跳过前 %d 帧冻结前缀，只校正新生成部分" % skip)

        cur = 图片序列[skip:].to(torch.float32)
        ref = 参考序列[skip:].to(torch.float32)
        if ref.shape[0] < cur.shape[0]:
            pad = ref[-1:].repeat(cur.shape[0] - ref.shape[0], 1, 1, 1)
            ref = torch.cat([ref, pad], dim=0)
        elif ref.shape[0] > cur.shape[0]:
            ref = ref[:cur.shape[0]]
        nb, h, w = cur.shape[0], cur.shape[1], cur.shape[2]
        k = max(16, min(h, w) // 8)

        def patches(t, i):
            return _patch_means(_luma(t[min(i, t.shape[0] - 1)]), 采样区, k)

        cur_p = [patches(cur, i) for i in range(nb)]
        ref_p = [patches(ref, i) for i in range(nb)]
        mid = nb // 2

        if 方式 == "偏移":
            per_frame = [_robust([r - c for r, c in zip(rp, cp)])
                         for rp, cp in zip(ref_p, cur_p)]
            est = per_frame if 逐帧 else [_median(per_frame)] * nb
            est = [max(-limit, min(limit, d)) for d in est]
            if 逐帧:
                est = _smooth(est, int(平滑帧数))
            else:
                est = [d * s for d in est]
            out = cur.clone()
            if 逐帧:
                for i in range(nb):
                    out[i] = cur[i] + est[i] * s
            else:
                out = cur + est[0]
            print("[凤希AI] 影调：采用 %+.2f 灰阶" % (est[mid] if 逐帧 else est[0]))
        else:
            per_frame = []
            for rp, cp in zip(ref_p, cur_p):
                ratios = [(r / c) if c > 1e-4 else 1.0 for r, c in zip(rp, cp)]
                per_frame.append(_robust(ratios))
            est = per_frame if 逐帧 else [_median(per_frame)] * nb

            # 采样给出的结论本身不可信时直接跳过 —— 这一段画面不动，
            # 交给下游的「接缝色彩对齐」按上一段末帧平移，段间不会跳
            base = est[mid] if 逐帧 else est[0]
            if not (GAIN_MIN <= base <= GAIN_MAX):
                print("[凤希AI] 影调：比值 ×%.4f 不可靠，本段跳过" % base)
                return (图片序列,)

            cur_m = _robust(cur_p[mid])
            max_g = 1.0 + limit / max(cur_m, 1e-3)
            est = [max(1.0 / max_g, min(max_g, g)) for g in est]
            if 逐帧:
                est = _smooth(est, int(平滑帧数))
            if 逐帧:
                out = cur.clone()
                for i in range(nb):
                    out[i] = cur[i] * (1.0 + (est[i] - 1.0) * s)
                g = 1.0 + (est[mid] - 1.0) * s
            else:
                g = 1.0 + (est[0] - 1.0) * s
                out = cur * g
            print("[凤希AI] 影调：采用 ×%.4f" % g)

        out = out.clamp_(0.0, 1.0).to(图片序列.dtype)
        if skip > 0:
            full = 图片序列.clone()
            full[skip:] = out
            out = full
        return (out,)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")
