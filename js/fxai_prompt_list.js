import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/**
 * 凤希AI - 多行提示词（行式素材 + 提示词编辑器）
 *
 * 与「影视剧场流场景管理」同款交互：每行前面是参考图缩略图选择区，
 * 点开复用全局 FxAiCharacterAssetsSelector 弹窗挑选素材，后面是提示词文本框。
 * 序列化成 [["提示词", "subdir/a.png,subdir/b.png"], ...] 写入隐藏字段 lines_data；
 * 兼容旧格式 ["提示词1", "提示词2"]（加载时参考图为空）。
 */

// 布局常量（与场景管理器同款列宽口径）
var COL_NUM = 28;
var COL_MATERIAL = 380;   // 素材缩略图区：一行 3 张 90px + 添加按钮
var COL_LINE_MIN = 220;
var COL_OPS = 87;
var COL_GAP = 6;
var ROW_MIN_HEIGHT = 120; // 单行最小高度：与左侧素材区一致（90 图 + 3 间距 + 16 标签 + 8 内边距 + 2 边框）
var ROW_ITEM_COUNT = 5;   // 序号/素材/提示词/↑↓✕(合并为一格计算)
var ROW_MIN_WIDTH = COL_NUM + COL_MATERIAL + COL_LINE_MIN + COL_OPS + COL_GAP * (ROW_ITEM_COUNT - 1);
var CONTAINER_PADDING_RIGHT = 5;
var NODE_MARGIN = 10;
var FIXED_WIDTH = ROW_MIN_WIDTH + CONTAINER_PADDING_RIGHT + NODE_MARGIN * 2 + 40;

function syncContainerWidth(node) {
    var el = node && node.scrollContainer;
    if (!el) return;
    var w = Math.max(ROW_MIN_WIDTH + CONTAINER_PADDING_RIGHT,
                     Math.round(node.size[0] - NODE_MARGIN * 2));
    if (node._fxContainerWidth !== w) {
        node._fxContainerWidth = w;
        el.style.width = w + "px";
        el.style.minWidth = w + "px";
    }
    if (el.scrollLeft) el.scrollLeft = 0;
}

function applyNodeWidth(node) {
    if (!node || !node.size) return;
    if (node.size[0] < FIXED_WIDTH) {
        node.size[0] = FIXED_WIDTH;
        node.setSize([FIXED_WIDTH, node.size[1]]);
    }
    syncContainerWidth(node);
}

app.registerExtension({
    name: "FxAiPromptList",
    beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "FxAiPromptList") return;

        var onNodeCreated = nodeType.prototype.onNodeCreated;
        var onConfigure = nodeType.prototype.onConfigure;
        var onSerialize = nodeType.prototype.onSerialize;
        var onDrawForeground = nodeType.prototype.onDrawForeground;

        nodeType.prototype.onNodeCreated = function () {
            var r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            this.lines = [];
            this.linesDataWidget = null;
            for (var i = 0; i < this.widgets.length; i++) {
                var w = this.widgets[i];
                if (w && w.name === "lines_data") {
                    this.linesDataWidget = w;
                    break;
                }
            }

            this.scrollContainer = document.createElement("div");
            this.scrollContainer.style.height = "100%";
            this.scrollContainer.style.overflowY = "auto";
            this.scrollContainer.style.overflowX = "auto";
            this.scrollContainer.style.margin = "5px 0";
            this.scrollContainer.style.paddingRight = CONTAINER_PADDING_RIGHT + "px";
            this.scrollContainer.style.paddingBottom = "36px";
            this.scrollContainer.style.boxSizing = "border-box";
            this.scrollContainer.style.position = "relative";
            this.addDOMWidget("lines_container", "container", this.scrollContainer);

            createHeader(this);

            var self = this;
            this.toolbar = document.createElement("div");
            this.toolbar.style.cssText = "display:flex;align-items:center;gap:6px;padding:4px 6px;box-sizing:border-box;position:fixed;left:0;right:0;bottom:0;background:var(--comfy-menu-bg,#1e1e1e);";

            var addBtn = document.createElement("button");
            addBtn.textContent = "➕ 添加一行";
            addBtn.style.cssText = "padding:4px 10px;border:none;border-radius:4px;cursor:pointer;background:#4a86e8;color:#fff;";
            addBtn.onclick = function () { addLine(self); };
            this.toolbar.appendChild(addBtn);

            var batchImgBtn = document.createElement("button");
            batchImgBtn.textContent = "🖼️ 批量选择素材";
            batchImgBtn.title = "选择一个或多个参考图，统一应用到所有行";
            batchImgBtn.style.cssText = "padding:4px 10px;border:none;border-radius:4px;cursor:pointer;background:#2a9d3f;color:#fff;";
            batchImgBtn.onclick = function () { openBatchMaterial(self); };
            this.toolbar.appendChild(batchImgBtn);

            var batchTextBtn = document.createElement("button");
            batchTextBtn.textContent = "📋 批量粘贴";
            batchTextBtn.style.cssText = "padding:4px 10px;border:none;border-radius:4px;cursor:pointer;background:#666;color:#fff;";
            batchTextBtn.onclick = function () { openBatchPopup(self); };
            this.toolbar.appendChild(batchTextBtn);

            this.scrollContainer.appendChild(this.toolbar);

            if (this.lines.length === 0) addLine(this);

            this.size[0] = FIXED_WIDTH;
            this.setSize(this.computeSize());
            syncContainerWidth(this);
            this.onResize = function (size) {
                if (size[0] < FIXED_WIDTH) {
                    this.size[0] = FIXED_WIDTH;
                    this.setSize([FIXED_WIDTH, size[1]]);
                }
                syncContainerWidth(this);
            };

            return r;
        };

        nodeType.prototype.onDrawForeground = function (ctx) {
            var r = onDrawForeground ? onDrawForeground.apply(this, arguments) : undefined;
            if (this.flags && this.flags.collapsed) return r;
            applyNodeWidth(this);
            return r;
        };

        nodeType.prototype.onConfigure = function (o) {
            var r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            var self = this;
            setTimeout(function () { applyNodeWidth(self); }, 0);
            if (!o || !o.widgets_values) return r;

            var data = null;
            for (var i = 0; i < o.widgets_values.length; i++) {
                var w = o.widgets_values[i];
                if (w && w.name === "lines_data") {
                    data = w.value;
                    break;
                }
            }
            if (!data) return r;

            try {
                var list = JSON.parse(data);
                if (Array.isArray(list)) {
                    while (this.lines.length > 0) removeLine(this, this.lines[0]);
                    for (var j = 0; j < list.length; j++) {
                        var entry = list[j];
                        var text = "";
                        var imgStr = "";
                        if (Array.isArray(entry)) {
                            text = entry[0] || "";
                            if (entry.length >= 2) imgStr = String(entry[1] || "");
                        } else if (entry && typeof entry === "object") {
                            text = entry["提示词文本"] || entry.text || "";
                            imgStr = entry["参考图"] || entry["素材"] || entry.imgStr || "";
                        } else {
                            text = entry || "";
                        }
                        addLine(this, String(text), String(imgStr));
                    }
                    if (this.lines.length === 0) addLine(this);
                }
            } catch (e) {
                console.error("[凤希AI] 多行提示词：加载数据失败", e);
            }
            return r;
        };

        nodeType.prototype.onSerialize = function (o) {
            o = o || {};
            o.widgets_values = o.widgets_values || [];

            if (this.linesDataWidget && this.lines) {
                var values = [];
                for (var i = 0; i < this.lines.length; i++) {
                    values.push([this.lines[i].value, this.lines[i].imgStr]);
                }
                var json = JSON.stringify(values);
                this.linesDataWidget.value = json;

                var found = false;
                for (var k = 0; k < o.widgets_values.length; k++) {
                    var ww = o.widgets_values[k];
                    if (ww && ww.name === "lines_data") {
                        ww.value = json;
                        found = true;
                        break;
                    }
                }
                if (!found) o.widgets_values.push({ name: "lines_data", value: json });
            }
            return onSerialize ? onSerialize.apply(this, arguments) : o;
        };
    },
});

function openBatchMaterial(node) {
    if (typeof window.FxAiCharacterAssetsSelector !== "function") {
        alert("素材选择器尚未加载，请刷新 ComfyUI 页面");
        return;
    }
    window.FxAiCharacterAssetsSelector("").then(function (val) {
        if (val === undefined || val === null || val === "") return;
        for (var i = 0; i < node.lines.length; i++) {
            var line = node.lines[i];
            line.imgStr = String(val);
            if (line.renderMaterialBox) line.renderMaterialBox();
        }
        updateHidden(node);
    });
}

function openBatchPopup(node) {
    const mask = document.createElement("div");
    mask.style.cssText = `
        position: fixed; top:0; left:0; width:100%; height:100%;
        background: rgba(0,0,0,0.6); z-index:9999;
        display: flex; align-items:center; justify-content:center;
    `;

    const dialog = document.createElement("div");
    dialog.style.cssText = `
        width: 720px; background: #2a2a2a; border: 1px solid #666;
        border-radius: 10px; padding: 15px; box-shadow: 0 0 20px #000;
        color: #fff; font-family: sans-serif;
    `;

    const title = document.createElement("div");
    title.textContent = "批量粘贴提示词";
    title.style.cssText = "font-size:16px; font-weight:bold; margin-bottom:8px; text-align:center;";

    const tip = document.createElement("div");
    tip.textContent = "一行一条提示词，空行自动忽略；支持直接粘贴 JSON 数组（[\"词1\",\"词2\"]），里面的括号、引号、换行都原样保留。已有参考图不受影响。";
    tip.style.cssText = "font-size:12px; color:#aaa; margin-bottom:10px; line-height:1.4;";

    const textarea = document.createElement("textarea");
    textarea.placeholder = "第一行提示词\n第二行提示词\n第三行提示词";
    textarea.style.cssText = `
        width: 100%; height: 320px; box-sizing: border-box;
        background: #1a1a1a; color: #fff; border: 1px solid #555;
        border-radius: 6px; padding: 10px; font-size:12px;
        font-family: monospace; resize: vertical;
    `;

    const bar = document.createElement("div");
    bar.style.cssText = "display:flex; justify-content:center; gap:10px; margin-top:12px;";

    const okBtn = document.createElement("button");
    okBtn.textContent = "✅ 确认粘贴";
    okBtn.style.cssText = "padding:6px 14px; background:#4a86e8; color:#fff; border:none; border-radius:4px; cursor:pointer;";

    const cancelBtn = document.createElement("button");
    cancelBtn.textContent = "❌ 取消";
    cancelBtn.style.cssText = "padding:6px 14px; background:#666; color:#fff; border:none; border-radius:4px; cursor:pointer;";

    bar.append(okBtn, cancelBtn);
    dialog.append(title, tip, textarea, bar);
    mask.append(dialog);
    document.body.append(mask);

    const close = () => document.body.removeChild(mask);
    cancelBtn.onclick = close;

    okBtn.onclick = () => {
        const items = parseBatchInput(textarea.value);
        if (items === null) {
            alert("JSON 数组格式有误，请检查中括号和引号是否成对");
            return;
        }
        if (items.length === 0) {
            alert("请输入内容");
            return;
        }
        // 粘贴前如果只有一行且是空的，先清掉，避免留一条空行
        if (node.lines.length === 1 && !node.lines[0].value && !node.lines[0].imgStr) {
            removeLine(node, node.lines[0]);
        }
        items.forEach(t => addLine(node, t, ""));
        alert(`成功粘贴 ${items.length} 条提示词`);
        close();
    };

    textarea.focus();
}

/**
 * 批量粘贴解析：优先按 JSON 数组（一条一个字符串，里面的括号/引号/换行都原样保留）；
 * 不是 JSON 才退回「一行一条」。返回 null 表示 JSON 格式有误，由调用方提示。
 */
function parseBatchInput(raw) {
    const text = (raw || "").trim();
    if (!text) return [];

    if (text.startsWith("[")) {
        try {
            const arr = JSON.parse(text);
            if (!Array.isArray(arr)) return null;
            return arr.map(v => (typeof v === "string" ? v : String(v == null ? "" : v)));
        } catch (e) {
            return null;
        }
    }

    return text.split(/\r?\n/).map(s => s.trim()).filter(s => s.length > 0);
}

function createHeader(node) {
    var header = document.createElement("div");
    header.style.display = "flex";
    header.style.alignItems = "center";
    header.style.gap = COL_GAP + "px";
    header.style.width = "100%";
    header.style.minWidth = ROW_MIN_WIDTH + "px";
    header.style.marginBottom = "6px";
    header.style.paddingLeft = "2px";
    header.style.boxSizing = "border-box";
    header.style.fontSize = "12px";
    header.style.fontWeight = "bold";
    header.style.color = "#ffffff";

    var labels = [
        { text: "序号", width: COL_NUM },
        { text: "参考图素材", width: COL_MATERIAL },
        { text: "提示词文本", flex: 1, marginRight: -COL_GAP * 2 },
        { text: "操作", width: COL_OPS }
    ];
    labels.forEach(item => {
        var span = document.createElement("span");
        span.textContent = item.text;
        span.style.textAlign = "center";
        if (item.width) span.style.minWidth = item.width + "px";
        if (item.flex) span.style.flex = item.flex;
        if (item.marginRight) span.style.marginRight = item.marginRight + "px";
        span.style.flexShrink = "0";
        span.style.overflow = "hidden";
        span.style.whiteSpace = "nowrap";
        header.appendChild(span);
    });
    node.scrollContainer.appendChild(header);
}

function addLine(node, defaultValue, defaultImgStr) {
    defaultValue = defaultValue || "";
    defaultImgStr = defaultImgStr || "";

    var row = document.createElement("div");
    row.style.display = "flex";
    row.style.flexWrap = "nowrap";
    row.style.alignItems = "flex-start";
    row.style.gap = COL_GAP + "px";
    row.style.width = "100%";
    row.style.minWidth = ROW_MIN_WIDTH + "px";
    row.style.marginBottom = "8px";
    row.style.boxSizing = "border-box";

    var lineNumLabel = document.createElement("span");
    lineNumLabel.textContent = (node.lines.length + 1) + ".";
    lineNumLabel.style.minWidth = COL_NUM + "px";
    lineNumLabel.style.textAlign = "center";
    lineNumLabel.style.color = "var(--fg-color)";
    lineNumLabel.style.opacity = "0.7";
    lineNumLabel.style.fontFamily = "monospace";
    lineNumLabel.style.fontSize = "12px";
    lineNumLabel.style.lineHeight = "1.5";
    lineNumLabel.style.marginTop = "6px";
    lineNumLabel.style.flexShrink = "0";
    row.appendChild(lineNumLabel);

    var item = {
        textarea: null,
        materialBox: null,
        row: row,
        value: defaultValue,
        imgStr: defaultImgStr,
        label: lineNumLabel
    };

    // 参考图素材缩略图区（与场景管理器同款）
    var materialBox = document.createElement("div");
    materialBox.style.flex = "0 0 " + COL_MATERIAL + "px";
    materialBox.style.minWidth = COL_MATERIAL + "px";
    materialBox.style.minHeight = ROW_MIN_HEIGHT + "px";
    materialBox.style.padding = "4px";
    materialBox.style.borderRadius = "4px";
    materialBox.style.border = "1px dashed var(--comfy-menu-border-color)";
    materialBox.style.backgroundColor = "var(--comfy-input-bg)";
    materialBox.style.boxSizing = "border-box";
    materialBox.style.cursor = "pointer";
    materialBox.style.display = "flex";
    materialBox.style.flexWrap = "wrap";
    materialBox.style.alignContent = "flex-start";
    materialBox.style.gap = "4px";
    materialBox.style.flexShrink = "0";
    materialBox.onclick = function (e) {
        if (e.target && e.target.tagName === "IMG") return;
        openMaterialSelector(item).then(function () {
            renderMaterialBox();
            updateHidden(node);
        });
    };
    row.appendChild(materialBox);
    item.materialBox = materialBox;

    function makeAddBox() {
        var addBox = document.createElement("div");
        addBox.className = "fxai-prompt-add-ref";
        addBox.title = "点击选择参考图（可多选，也可少选；已有图片可继续增删）";
        addBox.style.cssText = [
            "width:90px", "height:90px", "flex-shrink:0", "position:relative",
            "border-radius:4px", "border:1px dashed var(--comfy-menu-border-color)",
            "background:var(--comfy-input-bg)", "cursor:pointer",
            "display:flex", "flex-direction:column", "align-items:center", "justify-content:center",
            "gap:2px", "box-sizing:border-box",
        ].join(";");
        var plus = document.createElement("div");
        plus.textContent = "+";
        plus.style.cssText = "font-size:30px;line-height:30px;font-weight:300;color:#8ab4ff;";
        var caption = document.createElement("div");
        caption.textContent = "选择参考图";
        caption.style.cssText = "font-size:10px;color:#999;white-space:nowrap;";
        addBox.append(plus, caption);
        addBox.onclick = function (e) {
            e.stopPropagation();
            openMaterialSelector(item).then(function () {
                renderMaterialBox();
                updateHidden(node);
            });
        };
        return addBox;
    }

    function renderMaterialBox() {
        materialBox.innerHTML = "";
        var imgs = String(item.imgStr || "").split(",").map(function (s) { return s.trim(); }).filter(Boolean);
        if (imgs.length === 0) {
            materialBox.appendChild(makeAddBox());
            return;
        }
        imgs.forEach(function (path, index) {
            var parts = path.split("/");
            var sub = parts[0] || "";
            var fname = parts[1] || "";
            var wrap = document.createElement("div");
            wrap.style.width = "90px";
            wrap.style.flexShrink = "0";
            wrap.style.position = "relative";

            var img = document.createElement("img");
            img.style.cssText = "width:90px;height:90px;object-fit:cover;display:block;border-radius:4px;border:1px solid var(--comfy-menu-border-color);";
            img.onerror = function () { img.style.opacity = "0.3"; };
            if (sub && fname) {
                var params = "subdir=" + encodeURIComponent(sub) + "&filename=" + encodeURIComponent(fname);
                img.src = api.apiURL("/fxai/image/v2/preview?" + params + "&thumb=1");
                // 点开放大走原图（不带 thumb）
                img.title = "点击查看原图";
                img.onclick = function (e) {
                    e.stopPropagation();
                    window.open(api.apiURL("/fxai/image/v2/preview?" + params), "_blank");
                };
            }
            wrap.appendChild(img);

            var numTag = document.createElement("div");
            numTag.textContent = index + 1;
            numTag.style.cssText = "position:absolute;top:0;left:0;width:18px;height:18px;background:rgba(0,0,0,0.6);color:#fff;font-size:11px;text-align:center;line-height:18px;border-radius:0 0 4px 0;z-index:2;";
            wrap.appendChild(numTag);

            var delBtn = document.createElement("div");
            delBtn.textContent = "×";
            delBtn.title = "移除此图";
            delBtn.style.cssText = "position:absolute;top:0;right:0;width:18px;height:18px;background:#f54242;color:#fff;text-align:center;line-height:18px;font-size:13px;cursor:pointer;z-index:3;border-radius:0 0 0 4px;";
            delBtn.onmousedown = function (e) { e.stopPropagation(); };
            delBtn.onclick = function (e) {
                e.stopPropagation();
                var arr = String(item.imgStr || "").split(",").map(function (s) { return s.trim(); }).filter(Boolean);
                arr.splice(index, 1);
                item.imgStr = arr.join(",");
                renderMaterialBox();
                updateHidden(node);
            };
            wrap.appendChild(delBtn);

            var picLabel = document.createElement("input");
            picLabel.type = "text";
            picLabel.value = "<image" + (index + 1) + ">";
            picLabel.title = "双击选中便于复制（对应 image " + (index + 1) + " 参考图）";
            picLabel.style.cssText = "width:100%;height:16px;box-sizing:border-box;margin-top:3px;padding:0 2px;font-size:10px;text-align:center;color:var(--fg-color);background:var(--comfy-input-bg);border:1px solid var(--comfy-menu-border-color);border-radius:3px;";
            picLabel.onclick = function (e) { e.stopPropagation(); };
            picLabel.onmousedown = function (e) { e.stopPropagation(); };
            picLabel.onfocus = function () { picLabel.select(); };
            wrap.appendChild(picLabel);

            materialBox.appendChild(wrap);
        });
        // 常驻「＋」方块：已有图时仍可继续添加/更换，数量可多可少
        materialBox.appendChild(makeAddBox());
    }
    item.renderMaterialBox = renderMaterialBox;

    var textarea = document.createElement("textarea");
    textarea.placeholder = "输入本行提示词...";
    textarea.style.flex = "1";
    textarea.style.minWidth = COL_LINE_MIN + "px";
    textarea.style.height = ROW_MIN_HEIGHT + "px";
    textarea.style.minHeight = ROW_MIN_HEIGHT + "px";
    textarea.style.padding = "6px 8px";
    textarea.style.borderRadius = "4px";
    textarea.style.fontFamily = "monospace";
    textarea.style.fontSize = "12px";
    textarea.style.border = "1px solid var(--comfy-menu-border-color)";
    textarea.style.backgroundColor = "var(--comfy-input-bg)";
    textarea.style.color = "var(--fg-color)";
    textarea.style.resize = "vertical";
    textarea.style.boxSizing = "border-box";
    textarea.value = defaultValue;
    row.appendChild(textarea);
    item.textarea = textarea;

    var upBtn = makeBtn("↑", "上移此行", "#4a86e8");
    var downBtn = makeBtn("↓", "下移此行", "#4a86e8");
    var delBtn = makeBtn("✕", "删除此行", "#c52222");
    row.appendChild(upBtn);
    row.appendChild(downBtn);
    row.appendChild(delBtn);

    node.scrollContainer.appendChild(row);
    node.lines.push(item);
    renderMaterialBox();

    textarea.addEventListener("input", function () {
        item.value = textarea.value;
        updateHidden(node);
    });
    upBtn.onclick = function () { moveLine(node, item, -1); };
    downBtn.onclick = function () { moveLine(node, item, 1); };
    delBtn.onclick = function () { removeLine(node, item); };

    setTimeout(function () {
        node.scrollContainer.scrollTop = node.scrollContainer.scrollHeight;
    }, 10);

    updateHidden(node);
}

function openMaterialSelector(item) {
    if (typeof window.FxAiCharacterAssetsSelector !== "function") {
        alert("素材选择器尚未加载，请刷新 ComfyUI 页面");
        return Promise.resolve();
    }
    return window.FxAiCharacterAssetsSelector(String(item.imgStr || "")).then(function (val) {
        if (val !== undefined && val !== null) {
            item.imgStr = String(val);
        }
    });
}

function makeBtn(text, title, bg) {
    var btn = document.createElement("button");
    btn.textContent = text;
    btn.title = title;
    btn.style.width = "25px";
    btn.style.height = "25px";
    btn.style.borderRadius = "4px";
    btn.style.border = "none";
    btn.style.cursor = "pointer";
    btn.style.fontWeight = "bold";
    btn.style.backgroundColor = bg;
    btn.style.color = "#fff";
    btn.style.flexShrink = "0";
    btn.style.marginTop = "2px";
    return btn;
}

function moveLine(node, item, dir) {
    var index = node.lines.indexOf(item);
    if (index === -1) return;

    var newIndex = index + dir;
    if (newIndex < 0 || newIndex >= node.lines.length) return;

    var temp = node.lines[index];
    node.lines[index] = node.lines[newIndex];
    node.lines[newIndex] = temp;

    var container = node.scrollContainer;
    container.insertBefore(
        node.lines[newIndex].row,
        dir === -1 ? node.lines[index].row : node.lines[index].row.nextSibling
    );

    refreshLineNumbers(node);
    updateHidden(node);
}

function refreshLineNumbers(node) {
    for (var i = 0; i < node.lines.length; i++) {
        node.lines[i].label.textContent = (i + 1) + ".";
    }
}

function removeLine(node, item) {
    item.row.remove();
    var newLines = [];
    for (var i = 0; i < node.lines.length; i++) {
        if (node.lines[i] !== item) newLines.push(node.lines[i]);
    }
    node.lines = newLines;
    refreshLineNumbers(node);
    updateHidden(node);
}

function updateHidden(node) {
    if (!node.linesDataWidget) return;

    var values = [];
    for (var i = 0; i < node.lines.length; i++) {
        values.push([node.lines[i].value, node.lines[i].imgStr]);
    }
    var data = JSON.stringify(values);
    node.linesDataWidget.value = data;

    if (node.linesDataWidget.inputEl) {
        node.linesDataWidget.inputEl.value = data;
        var event = document.createEvent("Event");
        event.initEvent("input", true, true);
        node.linesDataWidget.inputEl.dispatchEvent(event);
    }
}
