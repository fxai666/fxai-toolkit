// ==============================================
// 凤希AI · 打开即加载指定工作流
// ==============================================
// 机制说明（2026-12-04 修订 v6）：
//   ComfyUI 的"默认工作流"本体 = 前端 bundle 里硬编码的 var K（已被 fxai_default_workflow.py 覆盖）
//   本扩展负责把"打开后真正加载的那个文件"锁死成 TARGETS[0]。
//
//   🔴 为什么 v5 仍然失效（2026-12-04 实测，前端 1.60.3）：
//      store.openWorkflow(wf, {force:true}) 里的第二个参数是**无效的**——store 版签名只有一个参数，
//      它只做「激活状态 + 标签」，**根本不重绘画布**；真正重画布的是内部 workflowService 的同名方法。
//      于是"标签名换了、画布还是上一次那条"，严重时前端把旧画布自动存回目标文件（工作流被串写）。
//
//   🔴 v6 做法：不再依赖任何 store 的 force 语义，改成
//      ① 从服务端把目标文件本体读出来（/userdata/<path>，绕开浏览器草稿 Draft.v2 与会话恢复）；
//      ② 用 app.loadGraphData(json, true, true, wfObj, {...}) 直接重建画布并绑定该工作流；
//      ③ 补 isModified=false，不留"未保存"圆点；隔拍复核，被前端恢复抢回来就再画一次。
//      这条路走的是前端自己写画布的同一入口，不碰内部单例，跨版本更稳。
//
//   🔴 v6 同时把启动页换成「展示型工作流」（2026-12-04 二次调整，同日三次调整加经验分享）：
//      启动页 = 信息公示 + 使用帮助 + 经验分享三个纯展示节点（无输入无输出，不参与生成）。
//      多节点工作流的指纹节点会重叠（千问三视图/四视图/图片处理都含 FxAiQwenImage21Edit），
//      旧草稿恢复时"标签名对、画布是上次那条"仍可能蒙混过关。启动页只有
//      FxAiBrandNotice + FxAiHelpGuide + FxAiExperienceShare 三个节点 + 精确节点数校验，认错概率归零；
//      即使被串写，坏掉的也只是可再生的展示页。
//   ⚠️ 2026-11-20 用户要求：**不再自动展开左侧工作流侧边栏**，已移除该逻辑。
import { app } from "../../scripts/app.js";

const TARGETS = [
    "凤希AI使用帮助",          // 启动页（信息公示 + 使用帮助 + 经验分享三个展示节点）
    "千问2.1图片处理",          // 生图
    "MiniMax影视剧场双采版",     // 影视剧场
];

// 每个目标工作流必须出现的特征节点（用于校验"画布内容真的换了"）
// 指录取自云端工作流文件真实节点类型（2026-12-04 核对）
const FINGERPRINT = {
    "凤希AI使用帮助": ["FxAiBrandNotice", "FxAiHelpGuide", "FxAiExperienceShare"],
    "千问2.1图片处理": ["FxAiQwenImage21Edit"],
    "MiniMax影视剧场双采版": ["FxAiMiniMaxImageToVideoV2", "FxAiScreenManager"],
};

// 精确节点数（只对启动页生效）：多一个少一个都判定为"画布不对"，强制重画。
const EXACT_NODES = { "凤希AI使用帮助": 3 };

const WINDOW_MS = 20000;
const POLL_MS = 400;
const RECHECK_MS = [600, 1600, 3200];   // 画完之后的复核时点（防前端会话恢复把旧画布盖回来）

function log(...a) {
    try { console.log("[fxai-default]", ...a); } catch (e) {}
}

function fileOf(name) {
    return name.replace(/\.json$/i, "") + ".json";
}

function findWorkflow(store, name) {
    const list = store.persistedWorkflows || [];
    const file = fileOf(name);
    return list.find((w) => w.path === "workflows/" + file)
        || list.find((w) => w.fullFilename === file)
        || list.find((w) => String(w.fullFilename || "").startsWith(name + "."))
        || null;
}

function isTarget(store, wf) {
    if (!wf) return false;
    const path = String(wf.path || wf.fullFilename || "");
    return TARGETS.some((n) => {
        const file = fileOf(n);
        return path === "workflows/" + file || path.startsWith(n + ".");
    });
}

// 当前画布的节点类型集合
function canvasTypes() {
    try {
        return new Set((app.graph?._nodes || []).map((n) => n.type));
    } catch (e) {
        return new Set();
    }
}

function canvasMatches(targetName) {
    const need = FINGERPRINT[targetName] || [];
    if (!need.length) return false;
    const have = canvasTypes();
    if (!need.every((t) => have.has(t))) return false;
    // 启动页这种"单节点且唯一"的工作流，直接卡死节点数，杜绝旧草稿蒙混。
    // 不比对 widget 值/连线的深签名：loadGraphData 后 litegraph 会重排 id，
    // 深比必然"永远不相等"，只会导致反复重画（v6 初版实测每开一次多画 3 次）。
    const exact = EXACT_NODES[targetName];
    if (typeof exact === "number" && (app.graph?._nodes?.length || 0) !== exact) return false;
    return true;
}

// 🔴 从服务端文件读本体：绕开浏览器草稿（Draft.v2）与会话恢复
async function readWorkflowFile(wf, name) {
    const path = wf?.path || ("workflows/" + fileOf(name));
    const r = await fetch("/userdata/" + encodeURIComponent(path), { cache: "no-store" });
    if (!r.ok) throw new Error("读取 " + path + " 失败 HTTP " + r.status);
    return await r.json();
}

// 🔴 启动页自适应视图：前端加载后自己的视图恢复会把两个节点挤到左上角并裁切
//    （实测 offset=[416,110] scale=0.9，节点包围盒中心却是 0）。这里按画布实际尺寸
//    重新算居中 + 缩放，保证两整块牌子第一次打开就完整可读。
function fitStartPage() {
    try {
        const nodes = app.graph?._nodes || [];
        if (!nodes.length) return;
        const ds = app.canvas.ds;
        const cv = app.canvas.canvas;
        const cw = cv.clientWidth || 1400;
        const ch = cv.clientHeight || 900;
        const pad = 56;
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const n of nodes) {
            minX = Math.min(minX, n.pos[0]);
            minY = Math.min(minY, n.pos[1]);
            maxX = Math.max(maxX, n.pos[0] + n.size[0]);
            maxY = Math.max(maxY, n.pos[1] + n.size[1]);
        }
        const scale = Math.min((cw - pad * 2) / (maxX - minX), (ch - pad * 2) / (maxY - minY), 1);
        ds.scale = scale;
        ds.offset[0] = cw / 2 - ((minX + maxX) / 2) * scale;
        ds.offset[1] = ch / 2 - ((minY + maxY) / 2) * scale;
        app.canvas.setDirty(true, true);
        log("启动页视图已对齐 scale=" + scale.toFixed(2));
    } catch (e) {
        log("启动页视图对齐失败（不影响使用）：", e);
    }
}

// 🔴 真正重画布：走前端自己的 loadGraphData(json, clean, restoreView, workflow, opts)
async function renderWorkflow(wf, name) {
    const json = await readWorkflowFile(wf, name);
    await app.loadGraphData(json, true, true, wf, {
        checkForRerouteMigration: false,
        deferWarnings: true,
        skipAssetScans: false,
    });
    try { wf.isModified = false; } catch (e) {}   // 旧画布已被磁盘内容覆盖，别留未保存圆点
    if (name === TARGETS[0]) {
        fitStartPage();
        // 画布尺寸/布局有一帧延迟，再补一次，避免首帧 clientHeight 还是 0
        requestAnimationFrame(() => fitStartPage());
        setTimeout(fitStartPage, 300);
    }
}

app.registerExtension({
    name: "fxai-default-workflow",
    async setup() {
        const started = Date.now();
        let finished = false;
        let done = false;      // 已成功把目标工作流画到前台
        let rechecks = 0;

        const tick = async () => {
            if (finished || Date.now() - started > WINDOW_MS) {
                finished = true;
                return;
            }
            const store = app.extensionManager?.workflow;
            if (!store) return;

            const open = store.openWorkflows || [];
            const cur = store.activeWorkflow;

            if (!cur || open.length === 0) return;      // 还在初始化
            const nodeCount = app.graph?._nodes?.length || 0;
            if (nodeCount === 0) return;                // 画布还没建好

            const targetName = TARGETS[0];

            let found = TARGETS.map((n) => findWorkflow(store, n)).filter(Boolean);
            if (found.length === 0) {
                try { await store.loadWorkflows(); } catch (e) {}
                found = TARGETS.map((n) => findWorkflow(store, n)).filter(Boolean);
            }
            if (found.length === 0) { finished = true; log("找不到目标工作流，跳过"); return; }

            const first = found[0];

            // 已经在前台且画布内容真对得上 → 收工
            if (isTarget(store, cur) && canvasMatches(targetName)) {
                done = true;
                finished = true;
                log("目标工作流已在前台（路径+结构指纹通过），跳过");
                return;
            }

            if (!first.isLoaded) {
                try { await first.load(); } catch (e) { log("目标工作流读取失败：", e); }
            }

            // 标签/激活状态先摆正（store 版只管状态与标签，不管画布）
            if (!isTarget(store, cur)) {
                try { await store.openWorkflow(first); } catch (e) { log("激活目标标签失败：", e); }
            } else {
                log("⚠️ 标签/路径是目标但画布内容不匹配（旧草稿/会话恢复），重画");
            }

            try {
                log("重画默认工作流 →", found.map((w) => w.path).join(", "));
                await renderWorkflow(first, targetName);
                done = true;
                finished = true;

                const rest = found.slice(1).map((w) => w.path);
                if (rest.length) {
                    try { store.openWorkflowsInBackground({ left: [], right: rest }); } catch (e) {}
                }
                if (cur && cur !== first && cur.isTemporary) {
                    try { await store.closeWorkflow(cur); } catch (e) {}
                }
                if (location.search) {
                    history.replaceState(null, "", location.pathname);
                }

                // 复核：前端自己的会话恢复可能晚一步把旧画布盖回来
                RECHECK_MS.forEach((ms) => {
                    setTimeout(async () => {
                        try {
                            rechecks++;
                            if (canvasMatches(targetName)) return;
                            log("复核发现画布又被改回去了，再画一次（第 " + rechecks + " 次）");
                            await renderWorkflow(first, targetName);
                        } catch (e) { log("复核重画失败：", e); }
                    }, ms);
                });
            } catch (e) {
                log("重画失败（不影响使用）：", e);
            }
        };

        const timer = setInterval(async () => {
            try { await tick(); } catch (e) { log(e); }
            if (finished) clearInterval(timer);
        }, POLL_MS);

        window.__fxaiDefaultWorkflowDone = () => done;
    },
});
