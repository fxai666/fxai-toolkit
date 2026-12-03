// ==============================================
// 凤希AI · 打开即加载指定工作流
// ==============================================
// 机制说明（2026-12-03 修订 v5）：
//   ComfyUI 的"默认工作流"本体 = 前端 bundle 里硬编码的 var K（已被 fxai_default_workflow.py 覆盖）
//   本扩展负责把"打开后真正加载的那个文件"锁死成 TARGETS[0]。
//   🔴 判定不能只看标签/路径——路径对但画布内容是旧的（本地草稿/会话恢复）时，
//      必须比对画布结构指纹，认不出目标内容就强制重开。
//   🔴 v4 的坑：store.openWorkflow(w) 对「已激活且未 force」的工作流直接返回 true，
//      根本不会重画画布——表现就是标签名对、画布还是旧的。v5 改成 force 重读 + force 重渲染。
//   ⚠️ 2026-11-20 用户要求：**不再自动展开左侧工作流侧边栏**，已移除该逻辑。
import { app } from "../../scripts/app.js";

const TARGETS = [
    "千问2.1图片处理",          // 生图
    "MiniMax影视剧场双采版",     // 影视剧场
];

// 每个目标工作流必须出现的特征节点（用于校验"画布内容真的换了"）
// 指录取自云端工作流文件真实节点类型（2026-11-20 核对）
const FINGERPRINT = {
    "千问2.1图片处理": ["FxAiQwenImage21Edit"],
    "MiniMax影视剧场双采版": ["FxAiMiniMaxImageToVideoV2", "FxAiScreenManager"],
};

const WINDOW_MS = 20000;
const POLL_MS = 400;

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

// 🔴 画布内容校验：光看节点类型还不够——同一份工作流的旧草稿也会有同样的节点，
// 但 widget 值/连线是旧的。再比一层结构指纹（节点 id+类型+widget 值 + 连线）。
function canvasMatches(targetName, savedState) {
    const need = FINGERPRINT[targetName] || [];
    if (!need.length) return false;
    const have = canvasTypes();
    if (!need.every((t) => have.has(t))) return false;
    const want = stateSignature(savedState);
    return !want || graphSignature() === want;
}

function sortNodes(nodes) {
    return nodes.map((n) => [n.id, n.type, JSON.stringify(n.widgets_values || [])])
        .sort((a, b) => String(a[0]).localeCompare(String(b[0]), undefined, { numeric: true }));
}

// 已保存工作流（state.links 是 [id, 源节点, 源槽, 目标节点, 目标槽, 类型]）
function stateSignature(state) {
    if (!state) return "";
    const links = (state.links || []).map((l) => l.slice(0, 5).join(":"));
    links.sort();
    return JSON.stringify({ nodes: sortNodes(state.nodes || []), links });
}

// 当前画布（litegraph 的 links 在 Map 里，也可能是对象）
function graphSignature() {
    try {
        const g = app.graph;
        const raw = g.links instanceof Map ? Array.from(g.links.values()) : Object.values(g.links || {});
        const links = raw.map((l) => [l.id, l.origin_id, l.origin_slot, l.target_id, l.target_slot].join(":"));
        links.sort();
        return JSON.stringify({ nodes: sortNodes(g._nodes || []), links });
    } catch (e) {
        return "";
    }
}

app.registerExtension({
    name: "fxai-default-workflow",
    async setup() {
        const started = Date.now();
        let finished = false;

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
            if (!first.isLoaded) {
                try { await first.load(); } catch (e) { log("目标工作流读取失败：", e); }
            }

            // 🔴 路径对 + 结构化指纹也对 → 才是真的在目标工作流上
            if (isTarget(store, cur) && canvasMatches(targetName, first.activeState)) {
                finished = true;
                log("目标工作流已在前台（路径+结构指纹通过），跳过");
                return;
            }
            if (isTarget(store, cur)) {
                log("⚠️ 标签/路径是目标但画布内容不匹配（旧草稿/会话恢复），强制重读+重渲染");
            }

            finished = true;
            try {
                log("强制打开默认工作流 →", found.map((w) => w.path).join(", "));
                const prev = cur;
                // openWorkflow 对「已激活且未 force」的工作流直接返回 true，不会重画画布。
                // 先从磁盘 force 重读（丢掉旧草稿），再 force 触发 loadGraphData 重渲染。
                await first.load({ force: true });
                first.isModified = false;   // 旧草稿已被磁盘内容覆盖，别留个"未保存"圆点
                await store.openWorkflow(first, { force: true, isCurrent: () => true });
                // 节点建模可能稍晚于 openWorkflow 返回，隔一拍回读校验
                setTimeout(() => {
                    log(canvasMatches(targetName, first.activeState)
                        ? "默认工作流已重渲染"
                        : "⚠️ 重渲染后画布仍与目标不一致，请手动重载页面");
                }, 400);
                const rest = found.slice(1).map((w) => w.path);
                if (rest.length) {
                    store.openWorkflowsInBackground({ left: [], right: rest });
                }
                if (prev && prev !== store.activeWorkflow && prev.isTemporary) {
                    try { await store.closeWorkflow(prev); } catch (e) {}
                }
                if (location.search) {
                    history.replaceState(null, "", location.pathname);
                }
            } catch (e) {
                log("打开失败（不影响使用）：", e);
            }
        };

        const timer = setInterval(async () => {
            try { await tick(); } catch (e) { log(e); }
            if (finished) clearInterval(timer);
        }, POLL_MS);
    },
});
