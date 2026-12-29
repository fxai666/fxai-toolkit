// Copyright (c) 2026 凤希AI/www.fxai.site
// Licensed under MIT License
// 商用需购买商业授权

/**
 * 凤希AI - 视频分段器V1 · 面板
 * ============================
 *
 * 和「音频分段器V2」同一个交互：选文件 → 时间轴打点 → 参数决定怎么切。
 * 区别只有底图：音频画波形，视频画等间隔抽帧拼成的胶片带。
 *
 * 画布分四层：
 *   顶部   当前帧预览 + 当前时间 / 段信息
 *   胶片带 整条视频等间隔抽 40 帧，一眼能看出画面在哪
 *   分段条 按当前参数算出来的段边界，段号标在里面
 *   标记   手动打的关键帧，橙色竖线
 *
 * 分段算法在这里复刻了一份（和后端 fxai_video_utils.build_frame_segments 对齐），
 * 只为画分段条；真正切段仍以后端为准。
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_CLASS = "FxAiVideoSegmenterV1";
// MiniMax H3 场景续接固定 2 个 video latent token = 5 帧（17k 推进 + 5 = 17k+5 合法窗口）
const RELAY_FRAMES = 5;
const DEFAULT_WIDTH = 900;
const DEFAULT_HEIGHT = 740;

// 画布只画时间轴（刻度 + 分段条 + 标记 + 播放头）和读数，
// 画面交给下面的真视频框——点时间轴任意位置，视频就跳过去。
const CANVAS_H = 136;
const INFO_TOP = 6;
const SEG_TOP = 96;
const SEG_H = 36;

// 视频框高度。900 宽的面板上 520 ≈ 5:3，比 16:9(489) 略方、比 4:3(652) 宽得多。
// 1280x768 这类素材正好铺满不留黑边，16:9 只差上下各 15px，4:3 左右各 88px。
const VIDEO_H = 520;

function getWidget(node, name) {
    return (node.widgets || []).find((widget) => widget?.name === name);
}

function hideWidget(widget) {
    if (!widget || widget.__fxaiHidden) return;
    widget.__fxaiOriginalType = widget.type;
    widget.__fxaiOriginalComputeSize = widget.computeSize;
    widget.__fxaiOriginalSerializeValue = widget.serializeValue;
    const element = widget.inputEl || widget.element || widget.el;
    const targets = [element, element?.parentElement, element?.parentElement?.parentElement].filter(Boolean);
    if (targets.length) {
        widget.__fxaiElements = targets.map((target) => ({ target, cssText: target.style.cssText }));
        for (const { target } of widget.__fxaiElements) {
            target.style.display = "none";
            target.style.visibility = "hidden";
            target.style.height = "0";
            target.style.minHeight = "0";
            target.style.maxHeight = "0";
            target.style.margin = "0";
            target.style.padding = "0";
            target.style.border = "0";
            target.style.overflow = "hidden";
            target.style.pointerEvents = "none";
        }
    }
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.serializeValue = () => widget.value;
    widget.__fxaiHidden = true;
}

function resizeNode(node) {
    const computed = node.computeSize?.();
    const width = Math.max(DEFAULT_WIDTH, computed?.[0] ?? 0, Array.isArray(node.size) ? node.size[0] : 0);
    const height = Math.max(DEFAULT_HEIGHT, computed?.[1] ?? 0, Array.isArray(node.size) ? node.size[1] : 0);
    node.size = [width, height];
    app.graph.setDirtyCanvas(true, true);
}

function parseKeyframes(value) {
    try {
        const parsed = JSON.parse(String(value || "[]"));
        if (!Array.isArray(parsed)) return [];
        return parsed
            .map((item) => Number.parseFloat(item))
            .filter((item) => Number.isFinite(item) && item >= 0)
            .sort((left, right) => left - right);
    } catch {
        return [];
    }
}

function normalizeKeyframes(keyframes, duration, fps) {
    const step = fps > 0 ? 1 / fps : 0.1;
    const seen = new Set();
    const out = [];
    for (const value of keyframes || []) {
        let seconds = Math.max(0, Number(value) || 0);
        if (duration > 0) seconds = Math.min(seconds, Math.max(0, duration - step / 2));
        const frame = Math.round(seconds / step);
        if (seen.has(frame)) continue;
        seen.add(frame);
        out.push(frame * step);
    }
    out.sort((left, right) => left - right);
    return out;
}

function formatTime(seconds) {
    const clamped = Math.max(0, Number(seconds) || 0);
    const minutes = Math.floor(clamped / 60);
    const remainder = clamped - minutes * 60;
    return `${minutes}:${remainder.toFixed(3).padStart(6, "0")}`;
}

// 音量是「听这个素材」的习惯，不是工作流的一部分，所以存浏览器而不是存节点。
// 换节点、换工作流、刷新页面都还是上次那个值。没存过时默认 30，不吵。
const VOLUME_KEY = "fxai.videoSegmenter.volume";
const DEFAULT_VOLUME = 30;

function readVolume() {
    try {
        const raw = localStorage.getItem(VOLUME_KEY);
        // 没存过是 null，不能直接 Number(null)——那会得到 0，等于一上手就静音
        if (raw !== null) {
            const saved = Number(raw);
            if (Number.isFinite(saved) && saved >= 0 && saved <= 100) return saved;
        }
    } catch {
        /* 隐私模式下 localStorage 会抛，用默认值 */
    }
    return DEFAULT_VOLUME;
}

function writeVolume(value) {
    try {
        localStorage.setItem(VOLUME_KEY, String(value));
    } catch {
        /* 同上 */
    }
}

// ---------- 分段算法（与后端一致） ----------
function alignDownH3(frames) {
    if (frames < 5) return 5;
    return 17 * Math.floor((frames - 5) / 17) + 5;
}

function h3StepFrames(frames, relayOn = false) {
    // 分段续接只是开关，公式固定：推进 17k、首段 17k+5
    return Boolean(relayOn)
        ? Math.max(17, 17 * Math.floor(Math.max(0, frames) / 17))
        : Math.max(5, alignDownH3(frames));
}

function alignDownLtx(frames) {
    if (frames <= 9) return 9;
    return 8 * Math.floor((frames - 1) / 8) + 1;
}

function segmentFrames(avgDur, fps, model, relayOn = false) {
    const name = String(model || "").trim().toLowerCase();
    const raw = Math.round(avgDur * fps);
    if (["minimax", "minimax h3", "h3"].includes(name)) {
        return h3StepFrames(raw, relayOn);
    }
    if (name === "ltx") return Math.max(1, alignDownLtx(raw));
    return Math.max(1, raw);
}

// 末段合并阈值（秒）：-1 自动（平均分段时长 >10 秒按 5 秒，否则 3 秒）、0 不并、>0 按秒数。
function resolveTailMergeSeconds(avgDur, explicit) {
    const value = Number(explicit);
    if (Number.isFinite(value) && value >= 0) return value;
    return avgDur > 10 ? 5 : 3;
}

function buildFrameSegments(totalFrames, fps, keyframes, skipInitial, includeTail, avgSplit, avgDur, model, tailMerge, segmentRelay = false) {
    if (!(totalFrames > 0) || !(fps > 0)) return [];

    const markers = [];
    const seen = new Set();
    for (const sec of keyframes) {
        const frame = Math.round(Math.max(0, sec) * fps);
        if (frame > 0 && frame < totalFrames && !seen.has(frame)) {
            seen.add(frame);
            markers.push(frame);
        }
    }
    markers.sort((left, right) => left - right);

    const points = [0, ...markers, totalFrames];
    let segments = [];
    for (let i = 0; i < points.length - 1; i += 1) {
        segments.push({ start: points[i], count: points[i + 1] - points[i] });
    }
    if (skipInitial && segments.length > 1) segments = segments.slice(1);
    if (!includeTail && segments.length > 1) segments = segments.slice(0, -1);

    const minFrames = Math.max(1, Math.round(0.1 * fps));
    segments = segments.filter((seg) => seg.count >= minFrames);
    if (!segments.length) segments = [{ start: 0, count: totalFrames }];

    if (!(avgSplit && avgDur > 0)) return segments;

    const spanStart = segments[0].start;
    const last = segments[segments.length - 1];
    let spanEnd = last.start + last.count;
    const step = segmentFrames(avgDur, fps, model, segmentRelay);
    const relayOn = Boolean(segmentRelay) && ["minimax", "minimax h3", "h3"]
        .includes(String(model || "").trim().toLowerCase());

    // 分段续接：首段按 17k+5（step + RELAY_FRAMES）全量落盘，其余按 17k（step）推进，
    // 末段合并照旧按「末段合并秒数」执行，不额外截断源视频尾部。
    const out = [];
    let cursor = spanStart;
    let first = true;
    while (cursor < spanEnd) {
        const take = Math.min(relayOn && first ? step + RELAY_FRAMES : step, spanEnd - cursor);
        out.push({ start: cursor, count: take });
        cursor += take;
        first = false;
    }

    // 末段合并阈值（帧）。0 = 不并，末段剩多少算多少。
    const tailSeconds = resolveTailMergeSeconds(avgDur, tailMerge);
    const threshold = tailSeconds > 0 ? Math.round(tailSeconds * fps) : 0;
    if (threshold > 0 && out.length >= 2 && out[out.length - 1].count <= threshold) {
        const tail = out.pop();
        out[out.length - 1].count += tail.count;
    }
    return out;
}

// ---------- 上传 ----------
/**
 * 传到指定目录（dir 为空 = 视频库）。
 * 返回后端的完整回执 {name, path, rel, dir, index, size}；
 * /upload/image 只回一个文件名、落到 input 下就找不着，所以这里要完整回执。
 */
async function uploadFile(file, dir, onProgress) {
    const body = new FormData();
    body.append("file", file);
    return new Promise((resolve, reject) => {
        const req = new XMLHttpRequest();
        req.upload.onprogress = (event) => onProgress?.(event.loaded / event.total);
        req.onload = () => {
            let data = null;
            try { data = JSON.parse(req.responseText); } catch { /* 非 JSON 走下面的兜底 */ }
            if (req.status !== 200 || !data || data.error) {
                const error = new Error((data && data.error) || `上传失败: ${req.status}`);
                error.status = req.status;
                reject(error);
                return;
            }
            resolve(data);
        };
        req.onerror = () => reject(new Error("网络错误"));
        req.open("POST", api.apiURL(`/fxai/video/picker/upload?dir=${encodeURIComponent(dir || "")}`), true);
        req.send(body);
    });
}

/** 当前视频所在的目录（填的是目录就原样用）。 */
function videoDirOf(node) {
    let dir = String(getWidget(node, "视频文件")?.value || "").trim();
    if (/\.(mp4|avi|mov|mkv|flv|wmv|mpeg|mpg|webm)$/i.test(dir)) {
        dir = dir.replace(/[\\/][^\\/]*$/, "");
    }
    return dir;
}

// ---------- 面板 ----------
function buildEditor(node) {
    if (node.__fxaiVideoEditor) return node.__fxaiVideoEditor;

    const container = document.createElement("div");
    container.style.display = "flex";
    container.style.flexDirection = "column";
    container.style.gap = "6px";
    container.style.width = "100%";

    const toolbar = document.createElement("div");
    toolbar.style.display = "flex";
    toolbar.style.flexWrap = "wrap";
    toolbar.style.gap = "6px";
    toolbar.style.alignItems = "center";

    const pickButton = document.createElement("button");
    pickButton.textContent = "📁 选择视频";
    const uploadButton = document.createElement("button");
    uploadButton.textContent = "上传视频";
    const playButton = document.createElement("button");
    playButton.textContent = "播放";
    // 视频框不挂原生控制条：它自带的进度条和时间轴各画各的，
    // 拖动时两边不同步。播放/音量/定位统一收在这一行。
    const volumeWrap = document.createElement("label");
    volumeWrap.style.display = "flex";
    volumeWrap.style.alignItems = "center";
    volumeWrap.style.gap = "4px";
    volumeWrap.style.fontSize = "12px";
    volumeWrap.style.opacity = "0.85";
    const volumeIcon = document.createElement("span");
    volumeIcon.textContent = "🔊";
    const volume = document.createElement("input");
    volume.type = "range";
    volume.min = "0";
    volume.max = "100";
    volume.value = String(DEFAULT_VOLUME);
    volume.title = "音量";
    volume.style.width = "76px";
    volume.style.verticalAlign = "middle";
    volumeWrap.append(volumeIcon, volume);
    const addButton = document.createElement("button");
    addButton.textContent = "添加标记";
    const removeButton = document.createElement("button");
    removeButton.textContent = "删除选中";
    const status = document.createElement("div");
    status.style.fontSize = "12px";
    status.style.opacity = "0.85";
    status.style.flex = "1";
    status.style.minWidth = "220px";
    toolbar.append(pickButton, uploadButton, playButton, volumeWrap, addButton, removeButton, status);

    // 换算提示：秒数 → 实际每段帧数（按目标模型对齐），一行说清
    const hint = document.createElement("div");
    hint.style.fontSize = "12px";
    hint.style.lineHeight = "1.5";
    hint.style.padding = "4px 8px";
    hint.style.borderRadius = "6px";
    hint.style.background = "rgba(255,255,255,0.05)";
    hint.style.border = "1px solid rgba(255,255,255,0.10)";
    hint.style.color = "#9fb3c8";
    hint.style.fontFamily = "monospace";
    hint.style.whiteSpace = "pre-wrap";
    hint.textContent = "选好视频后显示「秒 → 实际帧数」的换算结果";

    const canvas = document.createElement("canvas");
    canvas.style.width = "100%";
    canvas.style.height = `${CANVAS_H}px`;
    canvas.style.border = "1px solid rgba(255,255,255,0.18)";
    canvas.style.borderRadius = "8px";
    canvas.style.background = "#111";
    canvas.style.cursor = "crosshair";
    canvas.style.display = "block";

    // 真视频框：画面交给它，时间轴只管定位。
    // 框高定死、内容 contain 居中，换素材时节点高度不会跳。
    // preload 用 auto：本地 HTTP 走磁盘缓存，不吃多少内存，
    // 但点到没缓冲的位置能立刻出画面，不用等。
    const video = document.createElement("video");
    video.preload = "auto";
    video.controls = false;
    video.playsInline = true;
    video.style.width = "100%";
    video.style.height = `${VIDEO_H}px`;
    video.style.objectFit = "contain";
    video.style.background = "#000";
    video.style.border = "1px solid rgba(255,255,255,0.18)";
    video.style.borderRadius = "8px";
    video.style.display = "block";

    // 恢复上次拖到的音量
    const savedVolume = readVolume();
    volume.value = String(savedVolume);
    volumeIcon.textContent = savedVolume <= 0 ? "🔇" : "🔊";
    video.volume = savedVolume / 100;
    video.muted = savedVolume <= 0;

    container.append(toolbar, hint, canvas, video);

    const domWidget = typeof node.addDOMWidget === "function"
        ? node.addDOMWidget("video_segment_editor", "video_segment_editor", container, {
            serialize: false,
            hideOnZoom: false,
            getValue: () => "",
            setValue: () => {},
        })
        : null;
    if (domWidget) domWidget.computeSize = () => [DEFAULT_WIDTH - 30, CANVAS_H + VIDEO_H + 78];

    const state = {
        node,
        container,
        canvas,
        video,
        status,
        playButton,
        info: null,
        segments: [],
        selectedIndex: 0,
        pointerDown: false,
        error: "",
        sig: "",
        backendSig: "",
    };
    node.__fxaiVideoEditor = state;

    const info = () => state.info || {};
    const totalFrames = () => Number(info().frames) || 0;
    const fps = () => Number(info().fps) || 0;
    const duration = () => Number(info().duration) || 0;

    const currentKeyframes = () => normalizeKeyframes(
        parseKeyframes(getWidget(node, "关键帧JSON")?.value), duration(), fps());

    const syncKeyframes = (nextKeyframes, preferredSelectedIndex = null) => {
        const keyframesWidget = getWidget(node, "关键帧JSON");
        const normalized = normalizeKeyframes(nextKeyframes, duration(), fps());
        if (keyframesWidget) {
            keyframesWidget.value = JSON.stringify(normalized.map((value) => Number(value.toFixed(4))));
        }
        state.selectedIndex = Math.max(0, Math.min(
            preferredSelectedIndex ?? state.selectedIndex,
            Math.max(0, normalized.length - 1)));
        render();
    };

    // 秒 → 帧的换算说明。三种模型对齐规则不同，这里把中间步骤也写出来，
    // 免得看到「填 10 秒、结果 226 帧」以为算错了。
    const updateHint = () => {
        const rate = fps();
        const avgDur = Number(getWidget(node, "平均分段时长")?.value) || 0;
        const model = String(getWidget(node, "目标模型")?.value || "标准").trim();
        const avgSplit = Boolean(getWidget(node, "是否平均分段")?.value);
        const relayOn = Boolean(getWidget(node, "分段续接")?.value)
            && ["minimax", "minimax h3", "h3"].includes(model.toLowerCase());

        if (!avgSplit) {
            hint.textContent = "未开启平均分段：只在关键帧处切，段长由标记位置决定";
            hint.style.color = "#8b98a6";
            return;
        }
        if (!(rate > 0) || !(avgDur > 0)) {
            hint.textContent = "选好视频后显示「秒 → 实际帧数」的换算结果";
            hint.style.color = "#8b98a6";
            return;
        }

        const raw = Math.max(1, Math.round(avgDur * rate));
        const step = segmentFrames(avgDur, rate, model, relayOn);
        const name = model.toLowerCase();
        let detail = "";

        const h3Name = ["minimax", "minimax h3", "h3"].includes(name);
        if (h3Name && relayOn) {
            detail = `${avgDur.toFixed(2)} 秒 × ${rate.toFixed(3)}fps = ${raw} 帧`
                + ` → 17k 对齐推进 ${step} 帧/段，首段固定 17k+5 = ${step + RELAY_FRAMES} 帧`;
        } else if (h3Name) {
            detail = `${avgDur.toFixed(2)} 秒 × ${rate.toFixed(3)}fps = ${raw} 帧`
                + ` → 17k+5 向下对齐 ${step} 帧/段（生成 ${step} 帧，保存按 ${rate.toFixed(3)}fps → ${(step / rate).toFixed(3)} 秒）`;
        } else if (name === "ltx") {
            detail = `${avgDur.toFixed(2)} 秒 × ${rate.toFixed(3)}fps = ${raw} 帧`
                + ` → 8k+1 向下对齐 ${step} 帧/段`;
        } else {
            detail = `${avgDur.toFixed(2)} 秒 × ${rate.toFixed(3)}fps = ${step} 帧/段（四舍五入到帧）`;
        }

        const segs = state.segments.length;
        const tailSeconds = resolveTailMergeSeconds(avgDur, getWidget(node, "末段合并秒数")?.value);
        const tailNote = tailSeconds > 0
            ? `· 末段 ≤${tailSeconds} 秒并入前一段` : "· 末段不合并";
        const cut = segs ? ` · 实际切成 ${segs} 段 ${tailNote}` : "";
        const perSeg = relayOn
            ? ` = 首段 ${((step + RELAY_FRAMES) / rate).toFixed(3)} 秒（17k+5），其余 ${(step / rate).toFixed(3)} 秒/段（17k）`
            : ` = ${(step / rate).toFixed(3)} 秒/段`;
        hint.textContent = `【${model}】${detail}${perSeg}${cut}`;
        hint.style.color = "#9fd6ff";
    };

    // 参数签名：任一影响分段的控件变化就重算，避免程序改值没触发 widget.callback 时
    // 面板仍显示旧段数（与后端执行结果不一致）。
    const signature = () => JSON.stringify([
        totalFrames(), fps(), currentKeyframes(),
        Boolean(getWidget(node, "跳过初始段")?.value),
        Boolean(getWidget(node, "包含尾部段")?.value),
        Boolean(getWidget(node, "是否平均分段")?.value),
        Number(getWidget(node, "平均分段时长")?.value) || 0,
        String(getWidget(node, "目标模型")?.value || "标准"),
        getWidget(node, "末段合并秒数")?.value,
        Boolean(getWidget(node, "分段续接")?.value),
    ]);

    // 后端执行完成后，state.segments 会被 executed 事件替换成后端真实分段数组；
    // 参数一变就清掉这份权威结果，回到实时预览算法。
    const syncIfNeeded = () => {
        const sig = signature();
        if (sig === state.sig) return;
        state.backendSig = "";
        state.sig = sig;
        recomputeSegments();
    };

    const recomputeSegments = () => {
        const total = totalFrames();
        const rate = fps();
        if (!(total > 0) || !(rate > 0)) {
            state.segments = [];
            state.segments = [];
            updateHint();
            return;
        }
        const model = String(getWidget(node, "目标模型")?.value || "标准").trim().toLowerCase();
        const relayOn = Boolean(getWidget(node, "分段续接")?.value)
            && ["minimax", "minimax h3", "h3"].includes(model);
        state.segments = buildFrameSegments(
            total,
            rate,
            currentKeyframes(),
            Boolean(getWidget(node, "跳过初始段")?.value),
            Boolean(getWidget(node, "包含尾部段")?.value),
            Boolean(getWidget(node, "是否平均分段")?.value),
            Number(getWidget(node, "平均分段时长")?.value) || 0,
            String(getWidget(node, "目标模型")?.value || "标准"),
            getWidget(node, "末段合并秒数")?.value,
            relayOn,
        );
        // 分段器算出的就是实际落盘数组：首段 17k+5 全量落盘，其余 17k。
        updateHint();
        state.sig = signature();
    };

    const segmentAt = (seconds) => {
        const rate = fps();
        if (!(rate > 0) || !state.segments.length) return -1;
        const frame = Math.round(seconds * rate);
        for (let index = 0; index < state.segments.length; index += 1) {
            const seg = state.segments[index];
            if (frame >= seg.start && frame < seg.start + seg.count) return index;
        }
        return -1;
    };

    const render = () => {
        const width = Math.max(720, Math.floor(container.clientWidth || DEFAULT_WIDTH));
        // 播放时 timeupdate 一秒回调好几次，重设 canvas 尺寸会重建整块后备缓冲
        // （900x136 约 490KB），所以只在宽度真变了才赋值。
        if (canvas.width !== width || canvas.height !== CANVAS_H) {
            canvas.width = width;
            canvas.height = CANVAS_H;
        }
        const context = canvas.getContext("2d");
        if (!context) return;

        context.fillStyle = "#101317";
        context.fillRect(0, 0, width, CANVAS_H);

        if (state.error) {
            context.fillStyle = "#ff8f8f";
            context.font = "13px sans-serif";
            context.fillText(state.error, 12, 24);
            return;
        }

        syncIfNeeded();

        const total = totalFrames();
        const rate = fps();
        const time = Number(video.currentTime) || 0;

        // ---- 读数 ----
        context.fillStyle = "#ffffff";
        context.font = "bold 24px monospace";
        context.fillText(formatTime(time), 12, INFO_TOP + 24);

        const frameNo = rate > 0 ? Math.round(time * rate) : 0;
        context.fillStyle = "#7f8c99";
        context.font = "11px monospace";
        context.fillText(
            `帧 ${frameNo} / ${total} · ${info().width || 0}x${info().height || 0} · ${rate.toFixed(3)}fps`,
            12, INFO_TOP + 44);

        const activeIndex = segmentAt(time);
        const relayOn = Boolean(getWidget(node, "分段续接")?.value)
            && ["minimax", "minimax h3", "h3"]
                .includes(String(getWidget(node, "目标模型")?.value || "").trim().toLowerCase());
        if (state.segments.length) {
            const seg = state.segments[Math.max(0, activeIndex)];
            const segText = activeIndex >= 0
                ? (relayOn
                    ? `第 ${activeIndex + 1}/${state.segments.length} 段 · 落盘 ${seg.start}~${seg.start + seg.count - 1}`
                      + `（${seg.count} 帧 / ${(seg.count / rate).toFixed(3)} 秒 · `
                      + (activeIndex === 0
                          ? `首段 17k+5 全量落盘，末尾 ${RELAY_FRAMES} 帧传下一段`
                          : `向前取 ${RELAY_FRAMES} 帧与上段同源，落盘 ${seg.count} 帧`) + `）`
                    : `第 ${activeIndex + 1}/${state.segments.length} 段 · 帧 ${seg.start}~${seg.start + seg.count - 1}`
                      + `（${seg.count} 帧 / ${(seg.count / rate).toFixed(3)} 秒）`)
                : `不在任何段内 · 共 ${state.segments.length} 段`;
            context.fillStyle = "#ffd166";
            context.font = "12px sans-serif";
            context.fillText(segText, 12, INFO_TOP + 64);
        } else {
            context.fillStyle = "#778";
            context.font = "12px sans-serif";
            context.fillText("还没读到视频信息", 12, INFO_TOP + 64);
        }

        // ---- 时间刻度：按每段落盘边界画，与分段条共用「帧号 / 总帧数」坐标系 ----
        context.fillStyle = "#6f8296";
        context.font = "10px monospace";
        const labelW = 52;
        const tickEvery = Math.max(1, Math.ceil(state.segments.length * labelW / Math.max(1, width)));
        state.segments.forEach((seg, index) => {
            const x = (seg.start / Math.max(1, total)) * width;
            context.fillRect(Math.min(width - 1, x), SEG_TOP - 5, 1, 5);
            if (index % tickEvery === 0) {
                context.fillText(formatTime(seg.start / rate), Math.min(width - labelW, x + 3), SEG_TOP - 12);
            }
        });
        if (state.segments.length) {
            const last = state.segments[state.segments.length - 1];
            const endFrame = last.start + last.count;
            const endX = (endFrame / Math.max(1, total)) * width;
            context.fillRect(Math.min(width - 1, endX), SEG_TOP - 5, 1, 5);
            context.fillText(formatTime(endFrame / rate), Math.min(width - labelW, endX - labelW + 3), SEG_TOP - 12);
        }

        // ---- 分段条 ----
        context.fillStyle = "#0e1318";
        context.fillRect(0, SEG_TOP, width, SEG_H);
        if (total > 0) {
            state.segments.forEach((seg, index) => {
                const x1 = (seg.start / total) * width;
                const x2 = ((seg.start + seg.count) / total) * width;
                context.fillStyle = index % 2 === 0 ? "#2c4358" : "#243a4d";
                context.fillRect(x1, SEG_TOP, Math.max(1, x2 - x1 - 1), SEG_H);
                if (x2 - x1 > 22) {
                    context.fillStyle = index === activeIndex ? "#ffd166" : "#9fd6ff";
                    context.font = "11px sans-serif";
                    context.fillText(String(index + 1), x1 + 3, SEG_TOP + 14);
                    if (x2 - x1 > 58) {
                        context.fillStyle = "#7fa8c8";
                        context.fillText(`${(seg.count / rate).toFixed(2)}s`, x1 + 3, SEG_TOP + 28);
                    }
                }
            });
            if (activeIndex >= 0) {
                const seg = state.segments[activeIndex];
                const x1 = (seg.start / total) * width;
                const x2 = ((seg.start + seg.count) / total) * width;
                context.strokeStyle = "#ffd166";
                context.lineWidth = 2;
                context.strokeRect(x1 + 1, SEG_TOP + 1, Math.max(2, x2 - x1 - 2), SEG_H - 2);
            }
        }

        // ---- 关键帧标记（选中那根更亮更粗） ----
        const keyframes = currentKeyframes();
        keyframes.forEach((seconds, index) => {
            const x = total > 0 ? (Math.round(seconds * rate) / total) * width : 0;
            context.strokeStyle = index === state.selectedIndex ? "#ffd166" : "#ff7f50";
            context.lineWidth = index === state.selectedIndex ? 3 : 2;
            context.beginPath();
            context.moveTo(x, SEG_TOP - 4);
            context.lineTo(x, SEG_TOP + SEG_H);
            context.stroke();
        });

        // ---- 播放头（与分段条同一帧坐标系） ----
        const playX = total > 0 ? (Math.min(frameNo, total) / total) * width : 0;
        context.strokeStyle = "#ffffff";
        context.lineWidth = 2;
        context.beginPath();
        context.moveTo(playX, SEG_TOP - 6);
        context.lineTo(playX, SEG_TOP + SEG_H);
        context.stroke();

        const firstCount = state.segments.length ? state.segments[0].count : 0;
        const restCount = state.segments.length > 1 ? state.segments[1].count : firstCount;
        const tailSeconds = resolveTailMergeSeconds(
            Number(getWidget(node, "平均分段时长")?.value) || 0,
            getWidget(node, "末段合并秒数")?.value);
        status.textContent = `标记 ${keyframes.length} · 分段 ${state.segments.length}`
            + (state.backendSig === state.sig ? " · 已与后端一致" : " · 预览")
            + ` · 末段合并 ${tailSeconds}s`
            + (relayOn && state.segments.length > 1 && rate > 0
                ? ` · 首段 ${(firstCount / rate).toFixed(2)}s，其余 ${(restCount / rate).toFixed(2)}s/段`
                : (firstCount && rate > 0 ? ` · 约 ${(firstCount / rate).toFixed(2)} 秒/段` : ""))
            + ` · 选中标记 ${state.selectedIndex + 1}`;
    };

    // ---------- 加载 ----------
    const loadVideo = async () => {
        const pathWidget = getWidget(node, "视频文件");
        const raw = String(pathWidget?.value || "").trim();
        state.error = "";
        state.info = null;
        state.segments = [];
        state.segments = [];
        if (!raw) {
            render();
            return;
        }

        try {
            const response = await fetch(api.apiURL(`/fxai/video/segments/info?path=${encodeURIComponent(raw)}`));
            const payload = await response.json();
            if (!response.ok) throw new Error(payload?.error || "读取视频信息失败");

            state.info = payload;
            // 填的是绝对路径时，服务端能算出 input 下的相对路径就写回控件，
            // 工作流换机器、走 API 调用都不用关心物理路径。
            // 但用户自己选了相对写法（/fxai/video/... 这种）就尊重他的选择，
            // 别又覆盖回绝对路径。
            const absolute = /^[a-zA-Z]:[\\/]/.test(raw) || raw.startsWith("\\\\");
            if (absolute && payload.rel && payload.rel !== raw && pathWidget) {
                pathWidget.value = payload.rel;
            }
            video.src = api.apiURL(`/fxai/video/segments/file?path=${encodeURIComponent(payload.path)}`);
            video.load();

            syncKeyframes(parseKeyframes(getWidget(node, "关键帧JSON")?.value), state.selectedIndex);
            recomputeSegments();
            render();
        } catch (error) {
            state.error = error?.message || String(error);
            render();
        }
    };

    const seekToPosition = (event) => {
        // 以 video 自己的时长为准：ffprobe 读的 format 时长和浏览器解析的
        // 可能差几十毫秒，用错的那个点末尾会 seek 不进去。
        const total = Number(video.duration) || duration();
        if (!(total > 0)) return;
        const rect = canvas.getBoundingClientRect();
        const offsetX = event.clientX - rect.left;
        const positionRatio = Math.max(0, Math.min(1, offsetX / rect.width));
        let target = positionRatio * total;
        const rate = fps();
        if (rate > 0) target = Math.round(target * rate) / rate;
        video.currentTime = Math.min(Math.max(0, target), Math.max(0, total - 0.001));

        const keyframes = currentKeyframes();
        if (!keyframes.length) {
            render();
            return;
        }
        let nearest = 0;
        let distance = Number.POSITIVE_INFINITY;
        for (let index = 0; index < keyframes.length; index += 1) {
            const gap = Math.abs(keyframes[index] - video.currentTime);
            if (gap < distance) {
                distance = gap;
                nearest = index;
            }
        }
        if (distance <= Math.max(0.05, total / 200)) state.selectedIndex = nearest;
        render();
    };

    // ---------- 交互 ----------
    pickButton.onclick = () => {
        const pathWidget = getWidget(node, "视频文件");
        let startDir = String(pathWidget?.value || "").trim();
        if (/\.(mp4|avi|mov|mkv|flv|wmv|mpeg|mpg|webm)$/i.test(startDir)) {
            startDir = startDir.replace(/[\\/][^\\/]*$/, "");
        }
        const picker = window.FxAiVideoPicker;
        if (typeof picker !== "function") {
            alert("视频选片窗口没加载出来，刷新一下页面再试");
            return;
        }
        picker(startDir).then((selection) => {
            if (!selection) return;
            // 选片窗口给三种写法：按目录+索引 / 完整路径 / 相对路径。
            // 这里只认后两种里的文件路径，索引模式对这个节点没意义。
            const target = selection.mode === "rel"
                ? selection.rel
                : (selection.path || selection.name);
            if (!target) return;
            if (pathWidget) {
                pathWidget.value = target;
                if (pathWidget.callback) pathWidget.callback(target);
            }
            loadVideo();
        });
    };

    uploadButton.onclick = () => {
        const fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.accept = "video/*";
        fileInput.multiple = true;
        fileInput.style.display = "none";
        document.body.appendChild(fileInput);
        fileInput.click();
        fileInput.onchange = async () => {
            if (!fileInput.files.length) {
                fileInput.remove();
                return;
            }
            const files = Array.from(fileInput.files);
            const originalText = uploadButton.textContent;
            uploadButton.disabled = true;
            try {
                // 优先落到当前视频所在目录；那个目录不在 视频库/input/output
                // 之内（或已经不存在）时后端会 403/404，退回视频库再传一次。
                const preferDir = videoDirOf(node);
                let last = null;
                for (let i = 0; i < files.length; i++) {
                    const file = files[i];
                    const tag = files.length > 1 ? `(${i + 1}/${files.length}) ` : "";
                    let payload;
                    try {
                        payload = await uploadFile(file, preferDir, (progress) => {
                            uploadButton.textContent = `${tag}上传中 ${Math.round(progress * 100)}%`;
                        });
                    } catch (error) {
                        if (error.status !== 403 && error.status !== 404) throw error;
                        payload = await uploadFile(file, "", (progress) => {
                            uploadButton.textContent = `${tag}上传中 ${Math.round(progress * 100)}%`;
                        });
                    }
                    last = payload;
                }
                // 相对根写法（/fxai/video/xxx.mp4）最稳：换机器、换盘符、走 API 都不用改
                const target = last.rel || last.path;
                const pathWidget = getWidget(node, "视频文件");
                if (pathWidget) {
                    pathWidget.value = target;
                    if (pathWidget.callback) pathWidget.callback(target);
                }
                await loadVideo();
            } catch (error) {
                alert(`上传失败: ${error.message}`);
            } finally {
                uploadButton.textContent = originalText;
                uploadButton.disabled = false;
                fileInput.remove();
            }
        };
    };

    playButton.addEventListener("click", async () => {
        if (video.paused) {
            // 播到结尾后再按播放：从头开始，否则会卡在最后一帧不动
            const total = Number(video.duration) || 0;
            if (video.ended || (total > 0 && video.currentTime >= total - 0.01)) video.currentTime = 0;
            try {
                await video.play();
            } catch (error) {
                console.warn("视频播放失败", error);
            }
        } else {
            video.pause();
        }
    });

    addButton.addEventListener("click", () => {
        let current = Number(video.currentTime) || 0;
        const rate = fps();
        if (rate > 0) current = Math.round(current * rate) / rate;
        if (duration() > 0) current = Math.min(current, duration() - 1 / Math.max(1, rate));
        const keyframes = parseKeyframes(getWidget(node, "关键帧JSON")?.value);
        keyframes.push(current);
        const normalized = normalizeKeyframes(keyframes, duration(), fps());
        const step = rate > 0 ? 1 / rate : 0.1;
        const bucket = Math.round(current / step);
        const preferred = normalized.findIndex((value) => Math.round(value / step) === bucket);
        syncKeyframes(normalized, preferred >= 0 ? preferred : normalized.length - 1);
        recomputeSegments();
        render();
    });

    removeButton.addEventListener("click", () => {
        const keyframes = currentKeyframes();
        if (!keyframes.length) return;
        keyframes.splice(state.selectedIndex, 1);
        syncKeyframes(keyframes, Math.max(0, state.selectedIndex - 1));
        recomputeSegments();
        render();
    });

    volume.addEventListener("input", () => {
        const level = Number(volume.value) / 100;
        video.volume = level;
        video.muted = level <= 0;
        volumeIcon.textContent = level <= 0 ? "🔇" : "🔊";
        writeVolume(volume.value);
    });

    video.addEventListener("play", () => { playButton.textContent = "暂停"; });
    video.addEventListener("pause", () => { playButton.textContent = "播放"; });
    video.addEventListener("timeupdate", render);
    video.addEventListener("loadedmetadata", () => {
        recomputeSegments();
        render();
    });
    video.addEventListener("seeked", render);

    canvas.addEventListener("pointerdown", (event) => { state.pointerDown = true; seekToPosition(event); });
    canvas.addEventListener("pointermove", (event) => { if (state.pointerDown) seekToPosition(event); });
    window.addEventListener("pointerup", () => { state.pointerDown = false; });

    // 参数一变就重算分段条，不用重新拉视频
    ["跳过初始段", "包含尾部段", "是否平均分段", "平均分段时长", "目标模型", "末段合并秒数", "分段续接"].forEach((name) => {
        const widget = getWidget(node, name);
        if (!widget || widget.__fxaiHooked) return;
        const original = widget.callback;
        widget.callback = function () {
            const result = original?.apply(this, arguments);
            recomputeSegments();
            render();
            return result;
        };
        widget.__fxaiHooked = true;
    });

    const pathWidget = getWidget(node, "视频文件");
    if (pathWidget && !pathWidget.__fxaiHooked) {
        const original = pathWidget.callback;
        pathWidget.callback = function () {
            const result = original?.apply(this, arguments);
            loadVideo();
            return result;
        };
        pathWidget.__fxaiHooked = true;
    }

    hideWidget(getWidget(node, "关键帧JSON"));

    // 后端执行的权威分段结果回灌面板：以后端输出的「分段时长列表」+「起始帧」重建，
    // 与 FxAiVideoSegmentLoad 的 round(value * fps) 同一公式，保证界面段数与实际执行一致。
    const onExecuted = (event) => {
        const detail = event?.detail || {};
        if (Number(detail.node) !== Number(node.id)) return;
        const output = detail.output || {};
        const durations = output[1] ?? output["分段时长列表"];
        const startFrame = Number(output[6] ?? output["起始帧"]) || 0;
        const rate = fps();
        if (!Array.isArray(durations) || !durations.length || !(rate > 0)) return;
        let cursor = startFrame;
        state.segments = durations.map((value) => {
            const count = Math.max(1, Math.round(Number(value) * rate));
            const seg = { start: cursor, count };
            cursor += count;
            return seg;
        });
        state.backendSig = signature();
        state.sig = state.backendSig;
        render();
    };
    if (node.__fxaiVideoExecHook) {
        api.removeEventListener?.("executed", node.__fxaiVideoExecHook);
    }
    node.__fxaiVideoExecHook = onExecuted;
    api.addEventListener("executed", onExecuted);

    state.render = render;
    state.reload = loadVideo;
    state.recompute = recomputeSegments;

    requestAnimationFrame(() => {
        render();
        loadVideo();
        resizeNode(node);
    });

    return state;
}

function refresh(node) {
    hideWidget(getWidget(node, "关键帧JSON"));
    const editor = buildEditor(node);
    const keyframes = normalizeKeyframes(
        parseKeyframes(getWidget(node, "关键帧JSON")?.value),
        editor.info?.duration || 0,
        editor.info?.fps || 0);
    editor.selectedIndex = Math.max(0, Math.min(editor.selectedIndex, Math.max(0, keyframes.length - 1)));
    if (editor.container.isConnected) editor.reload?.();
}

app.registerExtension({
    name: "FxAiVideoSegmenterV1",
    async beforeRegisterNodeDef(nodeType) {
        if (nodeType.comfyClass !== TARGET_CLASS) return;

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = originalOnConfigure?.apply(this, arguments);
            refresh(this);
            return result;
        };

        const originalOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const result = originalOnConnectionsChange?.apply(this, arguments);
            refresh(this);
            return result;
        };
    },
    async nodeCreated(node) {
        if (node.comfyClass !== TARGET_CLASS) return;
        buildEditor(node);
        refresh(node);
    },
});
