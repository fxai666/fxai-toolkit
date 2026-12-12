import { app } from "../../scripts/app.js";

/**
 * 凤希AI - 多行提示词 - 指定序号取用
 * 每行 = 一个可自己写的「序号」+ 一段提示词，序列化为 [[序号, 文本], ...]。
 * 后端按序号精确匹配取值，对不上就返回通用/尾部提示词。
 */
app.registerExtension({
    name: "FxAiMultiLinePromptMap",
    beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "FxAiMultiLinePromptMap") return;

        var onNodeCreated = nodeType.prototype.onNodeCreated;
        var onConfigure = nodeType.prototype.onConfigure;
        var onSerialize = nodeType.prototype.onSerialize;

        nodeType.prototype.onNodeCreated = function () {
            var r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            this.lines = [];
            this.linesDataWidget = null;
            for (var i = 0; i < this.widgets.length; i++) {
                var w = this.widgets[i];
                if (w && w.name === "lines_data") {
                    this.linesDataWidget = w;
                    (function (widget) {
                        setTimeout(function () { widget.hidden = true; }, 0);
                    })(w);
                    break;
                }
            }

            this.scrollContainer = document.createElement("div");
            this.scrollContainer.style.height = "100%";
            this.scrollContainer.style.overflowY = "auto";
            this.scrollContainer.style.overflowX = "hidden";
            this.scrollContainer.style.minWidth = "780px";
            this.scrollContainer.style.margin = "5px 0";
            this.scrollContainer.style.paddingRight = "5px";
            this.scrollContainer.style.boxSizing = "border-box";
            this.addDOMWidget("lines_container", "container", this.scrollContainer);

            createHeader(this);

            this.addWidget("button", "➕ 添加一行", null, (function (node) {
                return function () { addLine(node); };
            })(this));

            this.addWidget("button", "📋 批量粘贴", null, (function (node) {
                return function () { openBatchPopup(node); };
            })(this));

            if (this.lines.length === 0) addLine(this);

            const FIXED_WIDTH = 820;
            this.size[0] = FIXED_WIDTH;
            this.setSize(this.computeSize());
            this.onResize = (size) => {
                if (size[0] < FIXED_WIDTH) {
                    this.size[0] = FIXED_WIDTH;
                    this.setSize([FIXED_WIDTH, size[1]]);
                }
            };

            return r;
        };

        nodeType.prototype.onConfigure = function (o) {
            var r = onConfigure ? onConfigure.apply(this, arguments) : undefined;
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
                        var item = list[j];
                        var key = j + 1;
                        var text = "";
                        if (Array.isArray(item)) {
                            if (item.length >= 2) {
                                key = Number(item[0]);
                                if (isNaN(key)) key = j + 1;
                                text = item[1] || "";
                            } else if (item.length === 1) {
                                text = item[0] || "";
                            }
                        } else {
                            text = item || "";
                        }
                        addLine(this, key, text);
                    }
                    if (this.lines.length === 0) addLine(this);
                }
            } catch (e) {
                console.error("[凤希AI] 指定序号取用：加载数据失败", e);
            }
            return r;
        };

        nodeType.prototype.onSerialize = function (o) {
            o = o || {};
            o.widgets_values = o.widgets_values || [];

            if (this.linesDataWidget && this.lines) {
                var values = [];
                for (var i = 0; i < this.lines.length; i++) {
                    values.push([this.lines[i].no, this.lines[i].value]);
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

function nextKey(node) {
    var max = 0;
    for (var i = 0; i < node.lines.length; i++) {
        var n = Number(node.lines[i].no);
        if (!isNaN(n) && n > max) max = n;
    }
    return max + 1;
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
    tip.textContent = "一行一条提示词，空行忽略；序号按顺序自动往后排，粘完再逐行改序号即可。支持直接粘贴 JSON 数组，括号/引号/换行原样保留。";
    tip.style.cssText = "font-size:12px; color:#aaa; margin-bottom:10px; line-height:1.4;";

    const textarea = document.createElement("textarea");
    textarea.placeholder = "第一条提示词\n第二条提示词\n第三条提示词";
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
        if (node.lines.length === 1 && !node.lines[0].value) {
            removeLine(node, node.lines[0]);
        }
        items.forEach(t => addLine(node, nextKey(node), t));
        alert(`成功粘贴 ${items.length} 条提示词`);
        close();
    };

    textarea.focus();
}

/**
 * 批量粘贴解析：优先按 JSON 数组（一条一个字符串，括号/引号/换行原样保留）；
 * 不是 JSON 才退回「一行一条」。返回 null 表示 JSON 格式有误。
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
    header.style.gap = "6px";
    header.style.width = "100%";
    header.style.marginBottom = "6px";
    header.style.paddingLeft = "2px";
    header.style.boxSizing = "border-box";
    header.style.fontSize = "12px";
    header.style.fontWeight = "bold";
    header.style.color = "#ffffff";

    var labels = [
        { text: "序号", width: "56px" },
        { text: "提示词文本", flex: 1 },
        { text: "操作", width: "90px" }
    ];
    labels.forEach(item => {
        var span = document.createElement("span");
        span.textContent = item.text;
        span.style.textAlign = "center";
        if (item.width) span.style.minWidth = item.width;
        if (item.flex) span.style.flex = item.flex;
        span.style.flexShrink = "0";
        header.appendChild(span);
    });
    node.scrollContainer.appendChild(header);
}

function addLine(node, key, defaultValue) {
    if (key === undefined || key === null) key = nextKey(node);
    defaultValue = defaultValue || "";

    var row = document.createElement("div");
    row.style.display = "flex";
    row.style.alignItems = "flex-start";
    row.style.gap = "6px";
    row.style.width = "100%";
    row.style.marginBottom = "8px";
    row.style.boxSizing = "border-box";

    var noInput = document.createElement("input");
    noInput.type = "number";
    noInput.min = "0";
    noInput.step = "1";
    noInput.title = "取值时按这个序号精确匹配，可自行修改";
    noInput.style.width = "56px";
    noInput.style.height = "30px";
    noInput.style.padding = "0 6px";
    noInput.style.borderRadius = "4px";
    noInput.style.border = "1px solid var(--comfy-menu-border-color)";
    noInput.style.backgroundColor = "var(--comfy-input-bg)";
    noInput.style.color = "var(--fg-color)";
    noInput.style.textAlign = "center";
    noInput.style.flexShrink = "0";
    noInput.style.marginTop = "2px";
    noInput.value = key;

    var textarea = document.createElement("textarea");
    textarea.placeholder = "这个序号对应的提示词...";
    textarea.style.flex = "1";
    textarea.style.minWidth = "0";
    textarea.style.minHeight = "60px";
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

    var upBtn = makeBtn("↑", "上移此行", "#4a86e8");
    var downBtn = makeBtn("↓", "下移此行", "#4a86e8");
    var delBtn = makeBtn("✕", "删除此行", "#c52222");

    row.appendChild(noInput);
    row.appendChild(textarea);
    row.appendChild(upBtn);
    row.appendChild(downBtn);
    row.appendChild(delBtn);
    node.scrollContainer.appendChild(row);

    var item = {
        noInput: noInput,
        textarea: textarea,
        row: row,
        no: Number(key),
        value: defaultValue
    };
    node.lines.push(item);

    noInput.addEventListener("input", function () {
        var v = parseInt(noInput.value);
        if (isNaN(v) || v < 0) v = 0;
        item.no = v;
        updateHidden(node);
    });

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

function makeBtn(text, title, bg) {
    var btn = document.createElement("button");
    btn.textContent = text;
    btn.title = title;
    btn.style.width = "28px";
    btn.style.height = "28px";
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

    updateHidden(node);
}

function removeLine(node, item) {
    item.row.remove();
    var newLines = [];
    for (var i = 0; i < node.lines.length; i++) {
        if (node.lines[i] !== item) newLines.push(node.lines[i]);
    }
    node.lines = newLines;
    updateHidden(node);
}

function updateHidden(node) {
    if (!node.linesDataWidget) return;

    var values = [];
    for (var i = 0; i < node.lines.length; i++) {
        values.push([node.lines[i].no, node.lines[i].value]);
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
