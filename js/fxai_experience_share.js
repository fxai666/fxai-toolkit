// 凤希AI - 经验分享节点（前端自包含渲染）
// 一块「经验书架」：启动时向本地接口 /fxai/articles/latest 要最新 20 篇公众号干货，
// 渲染成卡片 + 分页，点击卡片跳公众号原文。接口不可用则用随包接口返回的 fallback。
// 凭据只留在后端，前端拿到的只有标题 / 摘要 / 链接 / 日期。
import { app } from "../../scripts/app.js";

const CONFIG = {
    title: "经验分享 · 最新干货",
    subtitle: "点标题直接读原文，公众号「凤希AI伴侣」更新就同步过来",
    api: "/fxai/articles/latest",
    limit: 20,
    pageSize: 5,          // 每页 5 条 → 20 条分 4 页
    footer: "📌 都是踩过坑写出来的实操记录。想系统学，先看旁边「使用帮助」里的教程。",
    moreUrl: "https://www.fxai.site/tutorial/index.html", // 线上实操教程页，与 brand_notice_config.json 的 tutorialUrl 同源
    moreText: "查看更多实操教程",
};

const FIX_W = 600;
const FIX_H = 508;

function cssText(pairs) { return pairs.join(";"); }

function clickable(el) {
    el.style.pointerEvents = "auto";
    el.style.cursor = "pointer";
    for (const ev of ["mousedown", "mouseup", "click", "dblclick"]) {
        el.addEventListener(ev, (e) => e.stopPropagation());
    }
    return el;
}

function fmtDate(s) {
    if (!s) return "";
    const m = String(s).match(/^(\d{4})-(\d{2})-(\d{2})/);
    return m ? (m[2] + "/" + m[3]) : String(s).slice(5, 10);
}

// 「查看更多」按钮：跳线上实操教程页（DOMWidget 内不能用 target=_blank，统一用 window.open）
function makeMoreButton() {
    const btn = document.createElement("button");
    btn.textContent = "🌐 " + CONFIG.moreText + " →";
    btn.title = CONFIG.moreUrl;
    btn.style.cssText = cssText([
        "width:100%", "min-height:32px",
        "border-radius:8px", "border:1px solid rgba(129,140,248,.4)",
        "background:linear-gradient(120deg,rgba(79,70,229,.28),rgba(192,38,211,.28))",
        "color:#c7d2fe", "font-size:11px", "font-weight:800", "letter-spacing:.3px",
    ]);
    clickable(btn);
    btn.addEventListener("mouseenter", () => {
        btn.style.background = "linear-gradient(120deg,rgba(79,70,229,.5),rgba(192,38,211,.5))";
        btn.style.color = "#fff";
    });
    btn.addEventListener("mouseleave", () => {
        btn.style.background = "linear-gradient(120deg,rgba(79,70,229,.28),rgba(192,38,211,.28))";
        btn.style.color = "#c7d2fe";
    });
    btn.addEventListener("click", () => window.open(CONFIG.moreUrl, "_blank", "noopener"));
    return btn;
}

// 卡片渐变色按页码循环，视觉上和使用帮助（暖色）区分开
const CARD_COLORS = [
    "linear-gradient(120deg,#2563eb,#4f46e5)",
    "linear-gradient(120deg,#0891b2,#0d9488)",
    "linear-gradient(120deg,#7c3aed,#c026d3)",
    "linear-gradient(120deg,#ea580c,#db2777)",
    "linear-gradient(120deg,#16a34a,#0d9488)",
];

app.registerExtension({
    name: "FxAiExperienceShare",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "FxAiExperienceShare") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

            for (const w of this.widgets || []) {
                if (w && w.name === "卡片版本") { w.hidden = true; break; }
            }

            const box = document.createElement("div");
            box.style.cssText = cssText([
                "width:100%", "height:100%", "box-sizing:border-box",
                "display:flex", "flex-direction:column", "gap:8px", "padding:2px",
                "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif",
                "pointer-events:none",
            ]);

            // 头部（冷色渐变，和"使用帮助"的暖色形成区分）
            const head = document.createElement("div");
            head.style.cssText = cssText([
                "display:flex", "flex-direction:column", "gap:3px",
                "padding:10px 14px", "border-radius:10px",
                "background:linear-gradient(120deg,#1d4ed8,#7c3aed,#c026d3)",
                "box-shadow:0 2px 10px rgba(79,70,229,.24)",
            ]);
            const h1 = document.createElement("div");
            h1.textContent = "📚 " + CONFIG.title;
            h1.style.cssText = cssText([
                "font-size:15px", "font-weight:800", "color:#fff", "letter-spacing:.2px",
            ]);
            const h2 = document.createElement("div");
            h2.textContent = CONFIG.subtitle;
            h2.style.cssText = cssText([
                "font-size:11px", "color:rgba(255,255,255,.9)",
            ]);
            head.appendChild(h1);
            head.appendChild(h2);

            // 状态条：显示来源和条数
            const status = document.createElement("div");
            status.style.cssText = cssText([
                "font-size:10px", "color:var(--fg-color)", "opacity:.6",
                "padding:0 3px", "min-height:13px",
            ]);
            status.textContent = "正在读取最新文章…";

            // 卡片区
            const rows = document.createElement("div");
            rows.style.cssText = cssText([
                "display:flex", "flex-direction:column", "gap:6px", "flex:1", "min-height:0",
            ]);

            // 分页条
            const pager = document.createElement("div");
            pager.style.cssText = cssText([
                "display:flex", "align-items:center", "justify-content:center",
                "gap:5px", "padding-top:2px", "min-height:22px",
            ]);

            const foot = document.createElement("div");
            foot.textContent = CONFIG.footer;
            foot.style.cssText = cssText([
                "font-size:10px", "line-height:1.55", "padding:7px 9px",
                "border-radius:8px", "color:#a5b4fc",
                "background:rgba(99,102,241,.1)",
                "border:1px solid rgba(99,102,241,.26)",
            ]);

            box.appendChild(head);
            box.appendChild(status);
            box.appendChild(rows);
            box.appendChild(pager);
            box.appendChild(makeMoreButton());   // 分页条下方：查看更多实操教程
            box.appendChild(foot);

            this.addDOMWidget("experience_share", "custom", box, { serialize: false });
            this.experienceShareBox = box;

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

            // ---------- 渲染逻辑 ----------
            let articles = [];
            let page = 0;

            function renderPage() {
                rows.replaceChildren();
                pager.replaceChildren();
                const size = CONFIG.pageSize;
                const pages = Math.max(1, Math.ceil(articles.length / size));
                if (page >= pages) page = 0;
                const slice = articles.slice(page * size, (page + 1) * size);

                if (!slice.length) {
                    const empty = document.createElement("div");
                    empty.textContent = "暂无文章数据";
                    empty.style.cssText = cssText([
                        "font-size:12px", "opacity:.6", "padding:24px", "text-align:center",
                    ]);
                    rows.appendChild(empty);
                    return;
                }

                slice.forEach((it, i) => {
                    const a = document.createElement("a");
                    const href = String(it.url || "");
                    a.href = href;
                    a.target = "_blank";
                    a.rel = "noopener noreferrer";
                    a.title = href;
                    a.style.cssText = cssText([
                        "display:flex", "align-items:center", "gap:9px",
                        "padding:7px 10px", "border-radius:8px",
                        "background:rgba(255,255,255,.05)",
                        "border:1px solid rgba(255,255,255,.12)",
                        "text-decoration:none", "color:var(--fg-color)",
                        "transition:background .15s,border-color .15s",
                    ]);
                    clickable(a);
                    a.addEventListener("mouseenter", () => {
                        a.style.background = "rgba(255,255,255,.12)";
                        a.style.borderColor = "rgba(255,255,255,.3)";
                    });
                    a.addEventListener("mouseleave", () => {
                        a.style.background = "rgba(255,255,255,.05)";
                        a.style.borderColor = "rgba(255,255,255,.12)";
                    });

                    const idx = document.createElement("div");
                    idx.textContent = String(page * size + i + 1).padStart(2, "0");
                    idx.style.cssText = cssText([
                        "width:26px", "height:26px", "flex:0 0 auto",
                        "display:flex", "align-items:center", "justify-content:center",
                        "font-size:11px", "font-weight:800", "color:#fff", "border-radius:7px",
                        "background:" + CARD_COLORS[(page * size + i) % CARD_COLORS.length],
                    ]);

                    const mid = document.createElement("div");
                    mid.style.cssText = cssText([
                        "flex:1", "min-width:0", "display:flex",
                        "flex-direction:column", "gap:1px",
                    ]);
                    const lb = document.createElement("div");
                    lb.textContent = it.title || "(无标题)";
                    lb.style.cssText = cssText([
                        "font-size:12px", "font-weight:700", "color:var(--fg-color)",
                        "white-space:nowrap", "overflow:hidden", "text-overflow:ellipsis",
                    ]);
                    // 副标题：公开接口不提供摘要，digest 后端已映射为分类中文标签，做成小胶囊
                    const catText = String(it.digest || "").trim();
                    if (catText) {
                        const ds = document.createElement("div");
                        ds.textContent = catText;
                        ds.style.cssText = cssText([
                            "align-self:flex-start", "font-size:10px", "line-height:15px",
                            "color:#a5b4fc", "padding:0 6px", "border-radius:99px",
                            "background:rgba(99,102,241,.16)",
                            "border:1px solid rgba(99,102,241,.28)", "white-space:nowrap",
                        ]);
                        mid.appendChild(lb);
                        mid.appendChild(ds);
                    } else {
                        mid.appendChild(lb);
                    }

                    a.appendChild(idx);
                    a.appendChild(mid);
                    const dateText = fmtDate(it.date);
                    if (dateText) {
                        const date = document.createElement("span");
                        date.textContent = dateText;
                        date.style.cssText = cssText([
                            "flex:0 0 auto", "font-size:10px", "opacity:.65", "white-space:nowrap",
                        ]);
                        a.appendChild(date);
                    }
                    rows.appendChild(a);
                });

                if (pages > 1) {
                    for (let p = 0; p < pages; p++) {
                        const btn = document.createElement("button");
                        btn.textContent = String(p + 1);
                        const active = p === page;
                        btn.style.cssText = cssText([
                            "min-width:24px", "height:22px", "padding:0 6px",
                            "border-radius:6px", "font-size:11px", "font-weight:700",
                            "border:1px solid " + (active ? "transparent" : "rgba(255,255,255,.18)"),
                            "color:" + (active ? "#fff" : "var(--fg-color)"),
                            "background:" + (active ? "linear-gradient(120deg,#4f46e5,#7c3aed)" : "rgba(255,255,255,.06)"),
                        ]);
                        clickable(btn);
                        btn.addEventListener("click", () => { page = p; renderPage(); });
                        pager.appendChild(btn);
                    }
                    const cnt = document.createElement("span");
                    cnt.textContent = "第 " + (page + 1) + "/" + pages + " 页 · 共 " + articles.length + " 篇";
                    cnt.style.cssText = cssText([
                        "font-size:10px", "opacity:.55", "margin-left:4px",
                    ]);
                    pager.appendChild(cnt);
                }
            }

            // 相对路径走当前 ComfyUI 同源；带 ?srv= 避免打开到上次连过的别的机器
            function apiUrl() {
                const origin = /^https?:/i.test(window.location.origin || "") ? window.location.origin : "";
                let u = CONFIG.api + "?limit=" + CONFIG.limit;
                if (origin) u += "&srv=" + encodeURIComponent(origin);
                return u;
            }

            async function load() {
                try {
                    const resp = await fetch(apiUrl(), { cache: "no-store" });
                    if (!resp.ok) throw new Error("HTTP " + resp.status);
                    const data = await resp.json();
                    if (!data || !Array.isArray(data.articles) || !data.articles.length) {
                        throw new Error("空数据");
                    }
                    articles = data.articles;
                    page = 0;
                    const src = data.source === "live" ? "实时公众号"
                        : data.source === "cache" ? "缓存" : "随包数据";
                    status.textContent = "已载入 " + articles.length + " 篇 · 来源：" + src
                        + (data.note ? "（" + data.note + "）" : "");
                } catch (e) {
                    status.textContent = "读取失败：" + (e && e.message ? e.message : e)
                        + " —— 请确认已装公众号技能包；或重启 ComfyUI 后重试。";
                    articles = [];
                }
                renderPage();
            }

            load();
            this.refreshExperience = load;

            return r;
        };
    },
});
