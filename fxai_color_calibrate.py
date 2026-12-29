# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""
色彩标定公共工具：校正灰阶 / 对比度 / 色温 / 色调 / 饱和度。

供「接缝色彩对齐」「首尾帧自动调整」「MiniMax H3 AV latent 续接回写」等节点共用，
所有色彩校正只认这一份口径，避免多处实现漂移。

两种参考模式（同一套公式，不摊开关）：
    1) 自参考（默认，换人 / 换画风用）：calibrate_self_sequence()
       不引源片，只在生成片自身时间轴上看「第 1 帧 → 后面各帧」的灰阶梯度；
       先用 tone_similarity 判同镜头，分镜切换就重置基准、不跨镜头硬套。
    2) 外参考（仅同画风）：calibrate_sequence()
       逐帧按参考序列对应帧标定，用于同镜头调色等参考与生成同源的场景。

核心顺序：
    生成图片序列 → 自参考同镜头梯度校正一次 → 落盘 mp4 + 用校色后的末尾
    5 帧重编码回写 AV latent 接点。下一段冻结前缀因此与落盘像素同源。

算法（一套固定公式，覆盖灰阶 / 色温 / 色调 / 对比度 / 饱和度）：
    统计粒度统一为「场」：全局统计 = 1×1 场（首尾帧模式），分区统计 = 4×4 场
    （自参考续接模式）。场里每格独立算同一套参数，经空间 3×3 平滑与时间
    移动平均后双线性插值回原尺寸，逐位置施加；因此既能拉齐整体灰阶，也能
    单独把局部肤色（如人脸红移）拉回锚帧，同时不受人物动作尖峰误伤。
    每一帧 i 都在降采样后统计「生成帧」与「参考帧」逐格的逐通道均值、
    标准差与 HSV 饱和度均值：
        gain_i = clamp(ref_std_i / cur_std_i, 0.5, 2.0)    # 对比度，逐通道
        bias_i = clamp(ref_mean_i - cur_mean_i, ±最大偏移)  # 灰阶/色温/色调
        sat_gain_i = clamp(ref_sat_i / cur_sat_i, 0.5, 2.0) # 饱和度
    随后对 gain / bias / sat_gain 做时间移动平均（顺滑、不逐帧闪），
    按「匹配强度」插值；施加顺序固定为：
        1) 先平移均值、再以均值为中心缩放对比度：
           out = (cur - cur_mean) * gain + (cur_mean + bias)
           输出均值恒为 cur_mean + bias（限幅只截断均值偏移，不会因 gain
           放大而把亮度推爆），输出标准差约为 gain * cur_std；
        2) 以每像素 V = max(R,G,B) 为中心缩放饱和度，不改色相与明度；
        3) 均值回拉，抵消饱和度缩放带来的通道均值微偏。
    平移后均值距 0/1 过近的近黑/近白帧自动收敛对比度放大，避免死黑/死白；
    偏置、对比增益、饱和增益均为双向对称（偏暗往上拉、偏亮往下拉）。
    前 overlap 帧冻结不动，其后立刻满额施加（因为冻结帧已校过色，与其后的
    第一帧同色阶，无需渐入；渐入反而会在接缝处留台阶）。

帧数不一致时（末段生成可能长于源片剩余帧）：
    前 min(N, M) 帧逐帧对应标定；生成比源片长时，多出的帧没有源片对应帧，
    不拿源片末帧反复补齐（末帧常是淡出黑场 / 过曝白场，会把新画面硬拉黑/拉白），
    而是沿用有效对应区末端最后 HOLD_TAIL_FRAMES 帧的参数中位数（淡出异常帧自动跳过）；
    源片更长则截断多余参考帧。参考帧全落在冻结前缀内时同样回退到末端参数。

前缀为什么默认不动：
    AV latent 续接的前 overlap 帧是上一段末尾的冻结帧（已按上一段自身基准校过色），
    与本段开头同源，所以原样保留就能无缝衔接；整段校完再把末尾 overlap 帧
    回写进下一段的 AV latent 接点，下一段以它为基准继续稳住色阶。
"""

import torch

try:
    from fxai_scene_relay import (
        RELAY_OVERLAP_FRAMES,
        RELAY_LATENT_T,
        relay_overlap_frames,
    )
except Exception:
    RELAY_OVERLAP_FRAMES, RELAY_LATENT_T = 5, 2
    relay_overlap_frames = None

GAIN_MIN, GAIN_MAX = 0.5, 2.0
SAT_GAIN_MIN, SAT_GAIN_MAX = 0.5, 2.0
EDGE_KEEP = 0.08
DEFAULT_SMOOTH_WINDOW = 9
DEFAULT_FADE_FRAMES = 1
HOLD_TAIL_FRAMES = 3      # 源片比生成短时，末端保持取最后几帧有效参数的中位数
REF_BLACK = 0.05          # 源片淡出黑场 / 过曝白场不作校色目标（约 13/255 灰阶）
REF_WHITE = 0.95
REF_FLAT_STD = 0.01
GRID = 4                      # 自参考分区统计粒度（4×4 格）
COLOR_GATE_TOL = 3.0 / 255.0  # 开头锚帧 vs 末尾帧的分区色彩容差（约 3 灰阶）


def tone_similarity(first, tail):
    """同镜头结构相似度：降采样去均值亮度余弦（0~1）。

    首尾帧自动调整与自参考梯度校正共用这一道门禁：
    只看明暗结构、不看色阶，所以色温/灰阶变化不会误判成换镜头。
    """
    a = first[:1, ..., :3].to(torch.float32)
    b = tail[:1, ..., :3].to(torch.float32)
    la = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    h, w = la.shape[1], la.shape[2]
    scale = 128.0 / max(h, w)
    th, tw = max(1, round(h * scale)), max(1, round(w * scale))
    sa = torch.nn.functional.interpolate(la[None], (th, tw), mode="area")[0, 0]
    sb = torch.nn.functional.interpolate(lb[None], (th, tw), mode="area")[0, 0]
    va = (sa - sa.mean()).reshape(-1)
    vb = (sb - sb.mean()).reshape(-1)
    denom = va.norm() * vb.norm()
    if denom < 1e-6:
        return 0.0
    return float((va * vb).sum() / denom)


def stable_ratio(first, tail, eps=0.03):
    """相邻帧「几乎没变」的像素占比（0~1），不假设人物位置/人数/背景明暗。

    用来区分「人物在画面里动」和「整个分镜换了」：
    同场景转脸/背对/多人物大动作，背景与未动区域仍占相当比例且逐值几乎不变；
    真分镜切换整帧重排，稳定像素很少。亮度差阈值 eps 默认 0.03（约 7.6/255 灰阶）。
    """
    a = first[:1, ..., :3].to(torch.float32)
    b = tail[:1, ..., :3].to(torch.float32)
    if a.shape != b.shape:
        b = torch.nn.functional.interpolate(
            b.permute(0, 3, 1, 2), (a.shape[1], a.shape[2]), mode="area"
        ).permute(0, 2, 3, 1)
    la = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    return float(((la - lb).abs() < eps).to(torch.float32).mean())


def overlap_frames(视频序号):
    """读本段对应接点 <段序号:03d>.pt 的 overlap_frames（按 seg 配对）；无 PT 或序号为负返回 0。"""
    if 视频序号 is None or int(视频序号) < 0 or relay_overlap_frames is None:
        return 0
    try:
        return max(0, int(relay_overlap_frames(int(视频序号))))
    except Exception as e:
        print(f"[凤希AI] 色彩标定：续接帧数读取失败：{type(e).__name__}: {e}")
        return 0


def _valid_ref_mask(ref_mean, ref_std):
    """源片淡出到近纯黑 / 纯白 / 近纯色时，该帧色阶无参考意义。

    除绝对黑/白阈值外，再按本段自身的中位亮度与对比度识别「相对淡出」：
    亮度与对比度同时塌缩的帧视为淡出，避免误伤整体暗调但对比正常的素材。
    """
    mean = ref_mean.mean(dim=1)
    std = ref_std.mean(dim=1)
    med_mean = mean.median().clamp_min(1e-4)
    med_std = std.median().clamp_min(1e-4)
    fade_out = ((std < 0.85 * med_std)
                & ((mean < 0.75 * med_mean)
                   | (mean > med_mean + 0.75 * (1.0 - med_mean))))
    return ((mean > REF_BLACK) & (mean < REF_WHITE)
            & (ref_std.max(dim=1).values > REF_FLAT_STD)
            & (~fade_out))


def _stats_field(seq, grid):
    """逐帧逐格统计均值/标准差/HSV 饱和度均值。

    grid=1 即全帧整体统计；grid>1 均分 grid×grid 格，每格独立统计，
    供分区修正场使用。返回 mean/std [N, G, G, 3]，sat [N, G, G]。
    """
    n, h, w, c = seq.shape
    x = seq.to(torch.float32)
    gh, gw = h // grid, w // grid
    x = x[:, :gh * grid, :gw * grid, :]
    blocks = x.reshape(n, grid, gh, grid, gw, c)
    mean = blocks.mean(dim=(2, 4))
    std = blocks.std(dim=(2, 4), unbiased=False).clamp_min(1e-4)
    mx, mn = x.max(dim=-1).values, x.min(dim=-1).values
    sat = ((mx - mn) / mx.clamp_min(1e-4)).reshape(
        n, grid, gh, grid, gw).mean(dim=(2, 4))
    return mean, std, sat


def _smooth_2d(field):
    """空间 3×3 平滑（边界重复），抑制单格人物动作造成的统计尖峰。"""
    if field.shape[1] < 3 or field.shape[2] < 3:
        return field
    x = field.permute(0, 3, 1, 2)
    p = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="replicate")
    return torch.nn.functional.avg_pool2d(p, 3, stride=1).permute(0, 2, 3, 1)


def _smooth_time_field(field, win):
    """沿帧维对 [N, G, G, C] 场做移动平均。"""
    n, g1, g2, c = field.shape
    return _smooth_1d(field.reshape(n, -1), win).reshape(n, g1, g2, c)


def _upsample_field(field, h, w):
    """[N, G, G, C] 场双线性插值回 [N, h, w, C]。"""
    if field.shape[1] == h and field.shape[2] == w:
        return field
    return torch.nn.functional.interpolate(
        field.permute(0, 3, 1, 2), (h, w), mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1)


def color_gap(anchor_frame, tail_frame, 容差=COLOR_GATE_TOL):
    """开头锚帧与末尾帧的分区色彩差门禁。

    比的是分区统计量，不是逐像素内容（人物动作不会误判成色差）：
        chroma = 各格 (R−B) 差的均值绝对值（局部红移 / 色温漂移）
        gray   = 各格亮度的均值绝对值（局部灰阶漂移）
        sat    = 各格 HSV 饱和度的均值绝对值
    用均值而非中位数：人脸等局部区域常不足半幅画面，中位数会漏检局部色偏。
    返回 (是否超容差, chroma, gray, sat)，数值单位 0~1。
    """
    if anchor_frame is None or tail_frame is None:
        return True, 0.0, 0.0, 0.0
    a, _, asat = _stats_field(anchor_frame[:1], GRID)
    t, _, tsat = _stats_field(tail_frame[:1], GRID)
    d = (a - t)[0]
    chroma = float((d[..., 0] - d[..., 2]).abs().mean().item())
    gray = float(d.mean(dim=-1).abs().mean().item())
    sat = float((asat - tsat)[0].abs().mean().item())
    return max(chroma, gray, sat) > float(容差), chroma, gray, sat


def _smooth_1d(seq, win):
    """沿帧维移动平均（边界重复端点），输入 [N, C] → [N, C]。"""
    n = seq.shape[0]
    if win <= 1 or n < 3:
        return seq
    half = max(1, int(win) // 2)
    padded = torch.cat(
        [seq[:1].expand(half, -1), seq, seq[-1:].expand(half + 1, -1)], dim=0)
    cs = torch.cumsum(padded, dim=0)
    idx = torch.arange(n, device=seq.device)
    return (cs[idx + 2 * half + 1] - cs[idx]) / (2 * half + 1)


def calibrate_sequence(图片序列, 参考序列, 最大偏移=12.0, 匹配对比度=True,
                       匹配强度=1.0, 平滑窗口=DEFAULT_SMOOTH_WINDOW,
                       渐入帧数=DEFAULT_FADE_FRAMES, 跳过前帧=0, 分区=False,
                       打印日志=True):
    """把图片序列逐帧标定到参考序列对应帧；返回新张量，不改输入。

    参数：
        图片序列: [N, H, W, 3]，0~1
        参考序列: [M, H, W, 3] 或 [1, H, W, 3]，源片对应帧
        最大偏移: 逐通道偏移上限（灰阶 0~255）
        匹配对比度: False 时只做均值平移
        匹配强度: 0~1，对增益与偏移做线性插值
        平滑窗口: gain/bias 的时间移动平均窗口（帧），越大越顺滑
        渐入帧数: 跳过前帧之后由 0 渐入到 1 的帧数
        跳过前帧: 开头冻结前缀帧数，原样保留不动
        分区: False = 1×1 全帧整体统计（首尾帧模式）；True = 4×4 分区统计
              + 空间平滑 + 双线性插值，逐位置施加（自参考续接模式）
    """
    if 图片序列 is None or 图片序列.shape[0] == 0:
        return 图片序列
    limit = float(最大偏移 or 0.0) / 255.0
    strength = float(匹配强度) if 匹配强度 is not None else 1.0
    if 参考序列 is None or 参考序列.shape[0] == 0 or limit <= 0.0 or strength <= 0.0:
        return 图片序列

    n = 图片序列.shape[0]
    skip = max(0, min(int(跳过前帧 or 0), n - 1))
    cur = 图片序列[skip:].to(torch.float32)
    ref_all = 参考序列.to(torch.float32)
    ref = ref_all[skip:]
    m = cur.shape[0]
    if m <= 0:
        return 图片序列
    r = ref.shape[0]
    if r == 0:
        # 末段源片已到底：参考帧全落在冻结前缀内，退化为末端常数目标
        ref = ref_all[-1:]
        r = 1
    if r == 1:
        ref = ref.expand(m, -1, -1, -1)
        r = m
    k = min(m, r)  # 逐帧对应的有效帧数；多出部分沿用末端参数

    grid = GRID if 分区 else 1
    cur_mean, cur_std, cur_sat = _stats_field(cur, grid)
    ref_mean, ref_std, ref_sat = _stats_field(ref[:k], grid)
    cur_mean_all = cur_mean.mean(dim=(1, 2))  # [m, 3]，用于近黑/近白保护与均值回拉
    ref_mean_all = ref_mean.mean(dim=(1, 2))
    ref_std_all = ref_std.mean(dim=(1, 2))

    if 匹配对比度:
        raw_gain = (ref_std / cur_std[:k]).clamp(GAIN_MIN, GAIN_MAX)
    else:
        raw_gain = torch.ones_like(ref_std)
    raw_bias = (ref_mean - cur_mean[:k]).clamp(-limit, limit)
    raw_sat_gain = (ref_sat / cur_sat[:k].clamp_min(1e-4)).clamp(
        SAT_GAIN_MIN, SAT_GAIN_MAX).unsqueeze(-1)

    # 参考淡出黑场 / 过曝白场 / 近纯色帧不作校色目标：先把这些帧的参数
    # 前向填充为最近有效帧，再做时间平滑，避免平滑核把末端参数一起带偏。
    valid = _valid_ref_mask(ref_mean_all, ref_std_all)
    if not bool(valid.all()) and bool(valid.any()):
        idx = torch.arange(k, device=cur.device)
        first_valid = int(torch.nonzero(valid, as_tuple=False).flatten()[0])
        last = torch.cummax(torch.where(valid, idx, 0), dim=0).values.clamp_min(first_valid)
        raw_gain = raw_gain[last]
        raw_bias = raw_bias[last]
        raw_sat_gain = raw_sat_gain[last]

    # 分区模式先做空间平滑：抑制单格人物进出造成的统计尖峰，避免局部被硬拽
    if grid > 1:
        raw_gain = _smooth_2d(raw_gain)
        raw_bias = _smooth_2d(raw_bias)
        raw_sat_gain = _smooth_2d(raw_sat_gain)

    gain_k = 1.0 + (_smooth_time_field(raw_gain, 平滑窗口) - 1.0) * strength
    bias_k = _smooth_time_field(raw_bias, 平滑窗口) * strength
    sat_k = 1.0 + (_smooth_time_field(raw_sat_gain, 平滑窗口) - 1.0) * strength
    if m > k:
        # 生成比源片长（末段常见）：多出的帧无源片对应，不拿末帧反复补齐
        # （末帧常是淡出黑场/过曝白场，会把新画面硬拉黑/拉白），而是沿用
        # 有效对应区末端最后几帧的参数中位数。
        tail = torch.arange(max(0, k - HOLD_TAIL_FRAMES), k, device=cur.device)
        ext = m - k
        g_hold = gain_k[tail].median(dim=0).values.unsqueeze(0).expand(ext, -1, -1, -1)
        b_hold = bias_k[tail].median(dim=0).values.unsqueeze(0).expand(ext, -1, -1, -1)
        s_hold = sat_k[tail].median(dim=0).values.unsqueeze(0).expand(ext, -1, -1, -1)
        gain = torch.cat([gain_k, g_hold], dim=0)
        bias = torch.cat([bias_k, b_hold], dim=0)
        sat_gain = torch.cat([sat_k, s_hold], dim=0)
    else:
        gain, bias, sat_gain = gain_k, bias_k, sat_k

    # 近黑/近白场保护：平移后的均值越贴近 0 或 1，对比度放大越收敛，
    # 避免暗场被拉成死黑、亮场被推成死白；常规画面完全不触发。
    bias_all = bias.mean(dim=(1, 2))
    center = (cur_mean_all + bias_all).clamp(0.0, 1.0)
    edge = torch.minimum(center, 1.0 - center)
    cap = 1.0 + ((edge - EDGE_KEEP) / EDGE_KEEP).clamp_min(0.0) * (GAIN_MAX - 1.0)
    gain = gain.minimum(cap.view(m, 1, 1, 3))

    # 冻结前缀不动（已与上一段校色同源），其后默认满额施加，与冻结末帧无缝衔接；
    # 渐入帧数 > 1 仅用于特殊场景（如老 PT 未校色），默认 1 不留台阶
    fade = max(1, min(int(渐入帧数 or 1), m))
    weight = torch.ones((m, 1, 1, 1), device=cur.device, dtype=cur.dtype)
    if fade > 1:
        weight[:fade, 0, 0, 0] = torch.linspace(
            0.0, 1.0, fade, device=cur.device, dtype=cur.dtype)

    h, w = cur.shape[1], cur.shape[2]
    g = _upsample_field(gain, h, w)
    b = _upsample_field(bias, h, w)
    sg = _upsample_field(sat_gain, h, w)
    cm = cur_mean_all.view(m, 1, 1, 3)

    # 1) 先平移均值，再以全帧均值为中心缩放对比度（局部偏置场逐位置生效）
    target = ((cur - cm) * g + (cm + b)).clamp_(0.0, 1.0)

    # 2) 以每像素 V=max(R,G,B) 为中心缩放饱和度，不改色相与明度
    v = target.max(dim=-1, keepdim=True).values
    target = (v + (target - v) * sg).clamp_(0.0, 1.0)

    # 3) 均值回拉，抵消饱和度缩放/截断带来的逐通道均值微偏（保留局部修正场）
    t_mean = target.mean(dim=(1, 2)).view(m, 1, 1, 3)
    target = (target + (cm + bias_all.view(m, 1, 1, 3) - t_mean)).clamp_(0.0, 1.0)

    out = 图片序列.clone().to(torch.float32)
    out[skip:] = (cur + weight * (target - cur)).clamp_(0.0, 1.0)
    out = out.to(图片序列.dtype)

    if 打印日志:
        mid = max(0, min(k - 1, m // 2))
        extra = "" if m == k else "，超出 %d 帧沿用末端参数" % (m - k)
        print("[凤希AI] 色彩标定：%d 帧，对比增益 %s，饱和度增益 %.3f"
              % (m, "/".join("%.3f" % x for x in gain[mid].reshape(-1).tolist()[:3]),
                 sat_gain[mid].median().item()))
    return out


GLOBAL_TONE_BIAS_LIMIT = 128.0  # 灰阶 0~255：覆盖实测 +45.8 亮度差，可完整恢复原片色阶
GLOBAL_TONE_GAIN_RANGE = (0.5, 2.0)
GLOBAL_TONE_SCENE_MIN = 0.3     # 场景结构相似度门禁：同场景换人/换物仍校，连场景都换了才不校


def global_tone_stats(img):
    """全帧整体统计：亮度均值、亮度标准差（对比度）、HSV 饱和度均值、逐通道 RGB 均值。

    形状：mean/std/sat 为 [N,1,1,1]，rgb_mean 为 [N,1,1,3]。
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    mean = luma.mean(dim=(-2, -1), keepdim=True).unsqueeze(-1)
    std = luma.std(dim=(-2, -1), keepdim=True).unsqueeze(-1).clamp_min(1e-4)
    mx = img.max(dim=-1, keepdim=True).values
    mn = img.min(dim=-1, keepdim=True).values
    sat = ((mx - mn) / mx.clamp_min(1e-4)).mean(dim=(-2, -1), keepdim=True)
    rgb_mean = img.mean(dim=(-3, -2), keepdim=True)
    return mean, std, sat, rgb_mean


def calibrate_global_tone(图片序列, 参考序列, 匹配强度=1.0,
                          最大偏移=GLOBAL_TONE_BIAS_LIMIT, 场景相似度阈值=GLOBAL_TONE_SCENE_MIN,
                          整组门禁=False, 尾部渐出帧数=8, 打印日志=False):
    """把生成帧逐帧一对一地对齐到参考序列同位帧的全帧整体四属性。

    只解全帧整体统计量，不做逐像素映射、不分区、不动人物和画面内容：
        对比度    = 以全帧亮度均值为中心按亮度标准差比例缩放
        饱和度    = 以每像素 V=max 为中心按 HSV 饱和度比例缩放，不改色相与 V
        亮度+色偏 = 逐通道 RGB 均值平移（上限 最大偏移 灰阶），
                    同步拉回亮度与红绿偏高的暖色偏
    三个量互相扰动，迭代 5 次收敛。场景结构门禁逐帧一对一比对去均值明暗结构，
    不看色阶，换人/换物照常校；连场景都换了则原样保留。
        整组门禁=False：逐帧独立判定，只对同场景帧施加校正（整段用）
        整组门禁=True ：任一帧不达标则整组原样保留（前 5 帧替换用）

    帧数不匹配时：
        参考序列更长 → 只校生成帧全程，逐帧一对一；
        参考序列更短 → 对齐区按 尾部渐出帧数 把校正强度线性降到 0，
                        多出的生成帧保持原样，衔接处不出现硬跳（填 0 则不渐出）。
    """
    if 图片序列 is None or 图片序列.shape[0] == 0 or 参考序列 is None or 参考序列.shape[0] == 0:
        return 图片序列
    n = min(int(图片序列.shape[0]), int(参考序列.shape[0]))
    if n <= 0:
        return 图片序列
    strength = max(0.0, min(1.0, float(匹配强度)))
    if strength <= 0.0 or float(最大偏移 or 0.0) <= 0.0:
        return 图片序列
    src = 图片序列[:n, ..., :3].to(torch.float32).clamp(0.0, 1.0)
    ref = 参考序列[:n, ..., :3].to(torch.float32).clamp(0.0, 1.0)
    sims = [tone_similarity(src[i:i + 1], ref[i:i + 1]) for i in range(n)]
    if 整组门禁:
        if min(sims) <= 场景相似度阈值:
            return 图片序列
        valid = [True] * n
    else:
        valid = [s > 场景相似度阈值 for s in sims]
        if not any(valid):
            return 图片序列
    _, r_std, r_sat, r_rgb = global_tone_stats(ref)
    limit = float(最大偏移) / 255.0
    gmin, gmax = GLOBAL_TONE_GAIN_RANGE
    out = src.clone()
    for _ in range(5):
        m, s, _, _ = global_tone_stats(out)
        gain = (r_std / s).clamp(gmin, gmax)
        out = ((out - m) * gain + m).clamp(0.0, 1.0)
        _, _, sat, _ = global_tone_stats(out)
        sat_gain = (r_sat / sat.clamp_min(1e-4)).clamp(gmin, gmax)
        v = out.max(dim=-1, keepdim=True).values
        out = (v + (out - v) * sat_gain).clamp(0.0, 1.0)
        _, _, _, rgb = global_tone_stats(out)
        out = (out + (r_rgb - rgb).clamp(-limit, limit)).clamp(0.0, 1.0)
    _, _, _, rgb = global_tone_stats(out)
    out = (out + (r_rgb - rgb).clamp(-limit, limit)).clamp(0.0, 1.0)
    res = src + strength * (out - src)
    mask = torch.tensor(valid, device=src.device, dtype=torch.float32).view(n, 1, 1, 1)
    # 参考比生成短：对齐区末尾渐出到 0，与后面原样保持的帧平滑衔接
    fade_out = 0
    if 图片序列.shape[0] > n:
        fade_out = max(0, min(int(尾部渐出帧数 or 0), n))
        if fade_out > 0:
            tail = torch.linspace(1.0, 1.0 / fade_out, fade_out,
                                  device=src.device, dtype=torch.float32)
            mask[n - fade_out:n] *= tail.view(-1, 1, 1, 1)
    res = src + mask * (res - src)
    full = 图片序列.clone()
    full[:n] = res.to(图片序列.dtype)
    if 打印日志:
        extra = "，末尾 %d 帧渐出衔接" % fade_out if fade_out > 0 else ""
        tail_note = "，超出 %d 帧保持原样" % (图片序列.shape[0] - n) if 图片序列.shape[0] > n else ""
        print("[凤希AI] 整体影调对齐：%d/%d 帧已按参考同位帧对齐亮度/对比度/饱和度/色偏%s%s"
              % (sum(valid), n, extra, tail_note))
    return full


def calibrate_self_sequence(图片序列, 最大偏移=12.0, 匹配对比度=True,
                            匹配强度=1.0, 平滑窗口=DEFAULT_SMOOTH_WINDOW,
                            跳过前帧=0, 相似度阈值=0.9, 稳定像素阈值=0.35,
                            色彩容差=COLOR_GATE_TOL):
    """按生成片自身前后灰阶梯度自校正：同镜头才校，分镜切换重置基准。

    不引任何外部参考画风（换人/换画风时源片与生成分布不同，硬锚会染粉压闷）。
    分镜判据与场景几何无关：tone_similarity（全帧结构）与 stable_ratio（几乎
    未变的像素占比）**同时**低于阈值，即「整帧结构变了 + 大片像素也变了」才
    认定分镜硬切、以新镜头首帧为新基准；人物转脸/背对/多人物大动作只要画面
    还有未动区域就不误切。判据偏「宁可切、不漏切」：同镜头内误切只是提前
    重置基准（切点帧逐值不动、色阶连续，无可见跳变），漏切却会把新镜头
    拉回旧镜头色阶。
    同镜头内以段首帧为参考，逐帧走 calibrate_sequence 同一套公式修正
    缓慢累积的灰阶 / 对比度 / 色温 / 色调 / 饱和度漂移。开头冻结前缀原样保留。

    跳过前帧 > 0（AV latent 续接）时，冻结前缀就是上一段校色后的末尾帧、
    已随 AV latent 带过来，所以第一个同镜头段以**冻结前缀的均值帧**为基准
    （跨段色阶锚），而不是冻结之后的第 6 帧；否则会丢掉上一段色阶、逐段
    累积变暗/偏暖。切镜后的新镜头段仍以各自新镜头首帧为基准。
    """
    if 图片序列 is None or 图片序列.shape[0] < 2:
        return 图片序列
    n = 图片序列.shape[0]
    skip = max(0, min(int(跳过前帧 or 0), n - 2))
    m = n - skip
    cur = 图片序列[skip:].to(torch.float32)
    anchor = 图片序列[:skip].to(torch.float32).mean(dim=0, keepdim=True) if skip > 0 else None
    bounds = [0]
    thr = float(相似度阈值)
    stable_thr = float(稳定像素阈值)
    for i in range(1, m):
        if (tone_similarity(cur[i:i + 1], cur[i - 1:i]) < thr
                and stable_ratio(cur[i:i + 1], cur[i - 1:i]) < stable_thr):
            bounds.append(i)
    bounds.append(m)

    out = 图片序列.clone().to(torch.float32)
    segments = 0
    skipped = 0
    max_gap = 0.0
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < 2:
            continue
        use_anchor = (s == 0 and anchor is not None)
        ref_frame = anchor if use_anchor else cur[s:s + 1]
        tail_frame = cur[s:e][-min(5, e - s):].mean(dim=0, keepdim=True)
        need, chroma, gray, sat = color_gap(ref_frame, tail_frame, 容差=色彩容差)
        max_gap = max(max_gap, chroma, gray, sat)
        if need:
            ref = ref_frame.expand(e - s, -1, -1, -1)
            seg_out = calibrate_sequence(
                cur[s:e], ref, 最大偏移=最大偏移, 匹配对比度=匹配对比度,
                匹配强度=匹配强度, 平滑窗口=平滑窗口, 跳过前帧=0, 分区=True,
                打印日志=False,
            )
            # 段首帧就是本镜头基准，逐值不动（平滑窗口会把它带偏，这里钉回原值）；
            # 唯一例外是有冻结前缀锚的第 1 段：它的基准是冻结前缀，第 6 帧需向锚对齐
            if not use_anchor:
                seg_out[0] = cur[s]
        else:
            seg_out = cur[s:e]
            skipped += 1
        out[skip + s:skip + e] = seg_out
        segments += 1
    if segments > skipped:
        print("[凤希AI] 色彩标定：校正 %d 段，最大色差 %.1f" % (segments - skipped, max_gap * 255))
    return out.to(图片序列.dtype)


def repack_relay_latent(av_latent, images, video_vae,
                        overlap=None, latent_t=None):
    """把校色后的末尾 overlap 帧重新 VAE 编码，替换 AV latent 末尾 latent_t 个 video token。

    落盘像素已经过色彩标定，而采样输出的 AV latent 还是原色。若直接写接点，
    下一段开头冻结的帧就是原色，与校色后的新生成帧形成色跳并逐段累积。
    用同一视频 VAE 重编码校色后的末尾帧回写，使冻结前缀与落盘像素同源；
    audio latent 不动。
    """
    if not isinstance(av_latent, dict) or "samples" not in av_latent:
        return av_latent
    samples = av_latent["samples"]
    if not getattr(samples, "is_nested", False):
        return av_latent
    n_tail = int(overlap if overlap is not None else RELAY_OVERLAP_FRAMES)
    n_tok = int(latent_t if latent_t is not None else RELAY_LATENT_T)
    if video_vae is None or images is None or images.shape[0] < n_tail:
        return av_latent
    try:
        import comfy.nested_tensor
        video, audio = samples.unbind()
        tail = images[-n_tail:].detach().to(torch.float32)
        z = video_vae.encode(tail)
        if (z.ndim != 5 or z.shape[0] != video.shape[0]
                or z.shape[1] != video.shape[1]
                or z.shape[3] != video.shape[3] or z.shape[4] != video.shape[4]
                or z.shape[2] < n_tok):
            print("[凤希AI] 色彩标定：重编码尺寸不匹配，沿用原色")
            return av_latent
        v_new = video.clone()
        v_new[:, :, -n_tok:, :, :] = z[:, :, -n_tok:, :, :].to(
            device=video.device, dtype=video.dtype)
        print("[凤希AI] 色彩标定：校色结果已回写，末尾 %d 帧" % n_tail)
        return {"samples": comfy.nested_tensor.NestedTensor((v_new, audio))}
    except Exception as e:
        print("[凤希AI] 色彩标定：回写失败，沿用原色：%s: %s"
              % (type(e).__name__, e))
        return av_latent
