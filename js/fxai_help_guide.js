// 凤希AI - 使用帮助节点（完全自包含）
// 一块「新人指引牌」：把教程入口做成大按钮，摆在启动页工作流里。
// 改文案/换链接直接改本文件 DEFAULT_CONFIG，随节点版本更新即可。
import { app } from "../../scripts/app.js";

const DEFAULT_CONFIG = {
    title: "使用帮助 · 新手先看这里",
    subtitle: "第一次用，务必先看完对应教程再动手",
    // order 决定显示顺序；badge 是右侧小标签
    links: [
        {
            icon: "📖",
            label: "使用声明（使用前必读）",
            desc: "使用前必须先读完并同意《学习声明》，再开始动手操作",
            url: "https://www.fxai.site/notice.html",
            badge: "必读",
            color: "linear-gradient(90deg,#334155,#0f172a)",
            openNotice: true,   // 界面内 iframe 弹窗，和官网首页一致
        },
        {
            icon: "🎬",
            label: "新手第一步（3 分钟入门）",
            desc: "从打开界面到出第一张图，不知道点哪就先看这条",
            url: "https://www.fxai.site/tutorial/guide.html",
            badge: "入门",
            color: "linear-gradient(90deg,#16a34a,#0d9488)",
        },
        {
            icon: "📚",
            label: "工作流教程及案例",
            desc: "一条视频讲透一条工作流：生图 / 口播 / 短剧 / 音乐，附作品案例",
            url: "https://www.fxai.site/tutorial/index.html#workflow",
            badge: "必看",
            color: "linear-gradient(90deg,#2563eb,#4f46e5)",
        },
        {
            icon: "🚀",
            label: "全自动创作教程及案例",
            desc: "一台电脑跑通从装到出片，教程与作品案例都在这一页",
            url: "https://www.fxai.site/tutorial/index.html#auto",
            badge: "11:42",
            color: "linear-gradient(90deg,#7c3aed,#c026d3)",
        },
        {
            icon: "⚡",
            label: "极简画布（不碰节点直接出片）",
            desc: "选素材、填几个空就能出片，新手首选这条路",
            url: "https://www.fxai.site/tool/comfyui/canvas.html",
            // 外站页面，但页面里的「服务地址」要连当前这台 ComfyUI：
            // 渲染时按浏览器地址栏现取，云机给 ?instance=实例ID，其它远程地址给 ?srv=主机。
            passSrv: true,
            badge: "出片",
            color: "linear-gradient(90deg,#ea580c,#db2777)",
        },
        {
            icon: "🗂️",
            label: "资产管理（资产库）",
            desc: "上传和整理素材、角色图、场景图，出片前先把料放这儿",
            url: "/fxweb",          // 以 / 开头 = 同源，渲染时按当前访问地址拼
            badge: "本机",
            color: "linear-gradient(90deg,#0ea5e9,#0891b2)",
        },
    ],
    footer: "⚠️ 不看教程直接跑，八成会卡在素材路径和参数上。卡住了进群 775649071 问，别硬试。",
};

// 使用前必读：文案真身只有官网 notice.html 一份，和官网首页共用同一把 localStorage 钥匙。
const NOTICE_URL = "https://www.fxai.site/notice.html";
const NOTICE_KEY = "fxai_notice_seen_v1";
let noticeModal = null;

const FIX_W = 600;
const FIX_H = 520;

function cssText(pairs) { return pairs.join(";"); }

// 当前这台 ComfyUI 的访问前缀（浏览器地址栏的协议+主机，挂在子目录时带上目录）。
// 端口/域名可能是 127.0.0.1:8188、192.168.x.x:8188，也可能是云机子域
// （https://<实例ID>-8188.container.x-gpu.com，端口在子域，不是 :8188），只能现取不能写死。
function currentBase() {
    const loc = window.location || {};
    if (!/^https?:$/i.test(loc.protocol || "")) return "";
    const p = loc.pathname || "/";
    const cut = p.lastIndexOf("/");            // "/comfy/" 与 "/comfy/index.html" 都取 /comfy；根路径取空
    return (loc.origin || "") + (cut > 0 ? p.slice(0, cut) : "");
}

// 在 ? 与 # 之前插参数，别把已有的 hash 顶掉
function withParam(u, k, v) {
    const i = u.indexOf("#");
    const head = i >= 0 ? u.slice(0, i) : u;
    const tail = i >= 0 ? u.slice(i) : "";
    return head + (head.indexOf("?") >= 0 ? "&" : "?") + k + "=" + encodeURIComponent(v) + tail;
}

// 本机回路地址：控制台页面默认就取它，传过去没意义，还会被当成「云端模式」
function isLoopback(base) {
    return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/i.test(base);
}

// 云机子域 https://<实例ID>-<端口>.container.x-gpu.com 里的实例 ID（控制台按 ID 拼其它端口）
function cloudInstance(base) {
    const m = String(base || "").match(/^https:\/\/([a-z0-9][a-z0-9_-]{3,63})-\d+\.container\.x-gpu\.com$/i);
    return m ? m[1].toLowerCase() : "";
}

function clickable(el) {
    el.style.pointerEvents = "auto";
    el.style.cursor = "pointer";
    for (const ev of ["mousedown", "mouseup", "click", "dblclick"]) {
        el.addEventListener(ev, (e) => e.stopPropagation());
    }
    return el;
}

// ===== 使用前必读弹层（与官网首页同一套行为） =====
function noticeSeen() {
    try { return localStorage.getItem(NOTICE_KEY) === "1"; } catch (e) { return false; }
}

function markNoticeSeen() {
    try { localStorage.setItem(NOTICE_KEY, "1"); } catch (e) {}
}

function ensureNoticeModal() {
    if (noticeModal) return noticeModal;

    const wrap = document.createElement("div");
    wrap.style.cssText = cssText([
        "position:fixed", "inset:0", "z-index:100000", "display:none",
        "align-items:center", "justify-content:center",
        "background:rgba(8,15,30,.68)", "backdrop-filter:blur(3px)",
    ]);

    const box = document.createElement("div");
    box.style.cssText = cssText([
        "width:90%", "max-height:88vh", "display:flex",
        "flex-direction:column", "overflow:hidden", "border-radius:12px",
        "background:#fff", "box-shadow:0 24px 70px rgba(0,0,0,.45)",
    ]);

    const head = document.createElement("div");
    head.style.cssText = cssText([
        "display:flex", "align-items:center", "justify-content:space-between",
        "padding:12px 20px", "background:#101c31", "color:#fff",
    ]);
    const title = document.createElement("b");
    title.textContent = "📖 使用前必读 · 学习声明";
    title.style.cssText = "font-size:15px;font-weight:700;";
    const close = document.createElement("button");
    close.type = "button";
    close.textContent = "关闭 ✕";
    close.style.cssText = cssText([
        "cursor:pointer", "background:none", "border:none", "color:#cfe0ff",
        "font-size:14px", "font-weight:600", "padding:4px 10px", "border-radius:7px",
    ]);
    close.addEventListener("mouseenter", () => { close.style.background = "rgba(255,255,255,.12)"; });
    close.addEventListener("mouseleave", () => { close.style.background = "none"; });
    close.addEventListener("click", closeNoticeModal);
    head.appendChild(title);
    head.appendChild(close);

    // iframe 真身只有官网一份，首次打开时才设 src，别在后台白加载。
    const frame = document.createElement("iframe");
    frame.title = "学习声明";
    frame.loading = "lazy";
    frame.style.cssText = "display:block;width:100%;height:min(74vh,760px);border:0;background:#fff;";

    box.appendChild(head);
    box.appendChild(frame);
    wrap.appendChild(box);
    // 点遮罩空白处关闭，点内容区不关。
    wrap.addEventListener("click", (e) => { if (e.target === wrap) closeNoticeModal(); });
    (document.body || document.documentElement).appendChild(wrap);

    noticeModal = { wrap, frame };
    return noticeModal;
}

function openNoticeModal() {
    const m = ensureNoticeModal();
    if (!m.frame.getAttribute("src")) m.frame.src = NOTICE_URL;
    m.wrap.style.display = "flex";
}

function closeNoticeModal() {
    if (noticeModal) noticeModal.wrap.style.display = "none";
    markNoticeSeen();
}

// 与官网一致：首次进入弹一次（700ms 后），关闭后记住，不再打扰。
function scheduleFirstNotice() {
    if (noticeSeen()) return;
    const go = () => setTimeout(openNoticeModal, 700);
    if (document.readyState === "complete") go();
    else window.addEventListener("load", go, { once: true });
}

app.registerExtension({
    name: "FxAiHelpGuide",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "FxAiHelpGuide") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

            for (const w of this.widgets || []) {
                if (w && w.name === "卡片版本") { w.hidden = true; break; }
            }

            const box = document.createElement("div");
            box.style.cssText = cssText([
                "width:100%", "height:100%", "box-sizing:border-box",
                "display:flex", "flex-direction:column", "gap:9px", "padding:2px",
                "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif",
                "pointer-events:none",
            ]);

            // 头部（暖色渐变，和"资讯"区分的视觉信号）
            const head = document.createElement("div");
            head.style.cssText = cssText([
                "display:flex", "flex-direction:column", "gap:3px",
                "padding:11px 14px", "border-radius:10px",
                "background:linear-gradient(120deg,#f97316,#ef4444,#db2777)",
                "box-shadow:0 2px 10px rgba(239,68,68,.22)",
            ]);
            const h1 = document.createElement("div");
            h1.textContent = "📖 " + DEFAULT_CONFIG.title;
            h1.style.cssText = cssText([
                "font-size:15px", "font-weight:800", "color:#fff", "letter-spacing:.2px",
            ]);
            const h2 = document.createElement("div");
            h2.textContent = DEFAULT_CONFIG.subtitle;
            h2.style.cssText = cssText([
                "font-size:11.5px", "color:rgba(255,255,255,.9)",
            ]);
            head.appendChild(h1);
            head.appendChild(h2);

            // 入口行
            const rows = document.createElement("div");
            rows.style.cssText = cssText([
                "display:flex", "flex-direction:column", "gap:7px",
            ]);
            for (const it of DEFAULT_CONFIG.links || []) {
                // 两类都要「以当前访问地址为准」，不能落回本地 127.0.0.1：
                //   以 / 开头 = 同源页面（如资产库 /fxweb），按当前地址栏拼，带 ?srv= 免得连回上次那台；
                //   passSrv   = 外站页面但内部要连这台 ComfyUI（如极简画布 console），同样把主机带过去。
                let href = String(it.url || "");
                const base = currentBase();
                if (href.startsWith("/")) {
                    href = base + href;
                    if (base) href = withParam(href, "srv", base);
                } else if (it.passSrv && base) {
                    // 接收端（console.js）优先认 ?instance=，其次 ?host=/?url=/?srv=；
                    // 本机地址不传，让它走自带默认值，避免被判定成云端模式。
                    const inst = cloudInstance(base);
                    if (inst) href = withParam(href, "instance", inst);
                    else if (!isLoopback(base)) href = withParam(href, "srv", base);
                }
                const a = document.createElement("a");
                a.href = href;
                a.target = "_blank";
                a.rel = "noopener noreferrer";
                a.title = href;
                a.style.cssText = cssText([
                    "display:flex", "align-items:center", "gap:10px",
                    "padding:9px 11px", "border-radius:9px",
                    "background:rgba(255,255,255,.06)",
                    "border:1px solid rgba(255,255,255,.13)",
                    "text-decoration:none", "color:var(--fg-color)",
                    "transition:background .15s,border-color .15s",
                ]);
                clickable(a);
                if (it.openNotice) {
                    // 声明在界面内弹窗看，不跳走当前页（和官网首页「使用前必读」一样）。
                    a.addEventListener("click", (e) => { e.preventDefault(); openNoticeModal(); });
                }
                a.addEventListener("mouseenter", () => {
                    a.style.background = "rgba(255,255,255,.13)";
                    a.style.borderColor = "rgba(255,255,255,.3)";
                });
                a.addEventListener("mouseleave", () => {
                    a.style.background = "rgba(255,255,255,.06)";
                    a.style.borderColor = "rgba(255,255,255,.13)";
                });

                const icon = document.createElement("div");
                icon.textContent = it.icon;
                icon.style.cssText = cssText([
                    "width:30px", "height:30px", "flex:0 0 auto",
                    "display:flex", "align-items:center", "justify-content:center",
                    "font-size:17px", "border-radius:8px",
                    "background:" + it.color,
                ]);

                const mid = document.createElement("div");
                mid.style.cssText = cssText([
                    "flex:1", "min-width:0", "display:flex",
                    "flex-direction:column", "gap:2px",
                ]);
                const lb = document.createElement("div");
                lb.textContent = it.label;
                lb.style.cssText = cssText([
                    "font-size:12.5px", "font-weight:700", "color:var(--fg-color)",
                    "white-space:nowrap", "overflow:hidden", "text-overflow:ellipsis",
                ]);
                const ds = document.createElement("div");
                ds.textContent = it.desc;
                ds.style.cssText = cssText([
                    "font-size:10.5px", "color:var(--fg-color)", "opacity:.62",
                    "white-space:nowrap", "overflow:hidden", "text-overflow:ellipsis",
                ]);
                mid.appendChild(lb);
                mid.appendChild(ds);

                const badge = document.createElement("span");
                badge.textContent = it.badge;
                badge.style.cssText = cssText([
                    "flex:0 0 auto", "font-size:10px", "font-weight:700",
                    "color:#fff", "padding:3px 8px", "border-radius:10px",
                    "background:" + it.color, "white-space:nowrap",
                ]);

                a.appendChild(icon);
                a.appendChild(mid);
                a.appendChild(badge);
                rows.appendChild(a);
            }

            const foot = document.createElement("div");
            foot.textContent = DEFAULT_CONFIG.footer;
            foot.style.cssText = cssText([
                "font-size:10.5px", "line-height:1.65", "padding:8px 10px",
                "border-radius:8px", "color:#fbbf24",
                "background:rgba(251,191,36,.1)",
                "border:1px solid rgba(251,191,36,.28)",
            ]);

            box.appendChild(head);
            box.appendChild(rows);
            box.appendChild(foot);

            this.addDOMWidget("help_guide", "custom", box, { serialize: false });
            this.helpGuideBox = box;

            this.setSize([FIX_W, FIX_H]);
            this.onResize = function (size) {
                if (size[0] < FIX_W || size[1] < FIX_H) {
                    this.setSize([Math.max(FIX_W, size[0]), Math.max(FIX_H, size[1])]);
                }
            };
            setTimeout(() => {
                this.setSize([FIX_W, FIX_H]);
                if (window.app && app.graph) app.graph.setDirtyCanvas(true, true);
            }, 80);

            return r;
        };
    },
});

scheduleFirstNotice();
