import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// ---------------------------------------------------------------------------
// 布局常量：节点宽度 / 各列宽度全部从这里推，别再散落魔法数。
// 台词列是唯一的弹性列，其余都按固定宽累加，这样才能反推出节点最小宽度。
// ---------------------------------------------------------------------------
var COL_NUM = 30;          // 序号 "1."
var COL_DURATION = 74;     // 时长输入框 60 + 左右 padding 12 + 边框 2
var COL_RELAY = 60;        // 场景续接勾选框
var COL_MATERIAL = 480;    // 素材缩略图区（每行 4 张 90px + "＋"）
var COL_LINE_MIN = 200;    // 台词列最小宽度，再窄就没法打字
var COL_OPS = 87;          // ↑ ↓ ✕ 三个按钮 25*3 + 间距 6*2
var COL_GAP = 6;           // 列间距
var ROW_ITEM_COUNT = 8;    // 序号/时长/续接/素材/台词/↑/↓/✕
var ROW_MIN_WIDTH = COL_NUM + COL_DURATION + COL_RELAY + COL_MATERIAL +
                    COL_LINE_MIN + COL_OPS + COL_GAP * (ROW_ITEM_COUNT - 1);
var CONTAINER_PADDING_RIGHT = 5;
var NODE_MARGIN = 10;      // ComfyUI 给 DOM widget 左右各留的空
// 节点最小宽度 = 行最小宽 + 容器右内边距 + 节点左右留白 + 台词再多留 60
var FIXED_WIDTH = ROW_MIN_WIDTH + CONTAINER_PADDING_RIGHT + NODE_MARGIN * 2 + 60;

// 把内层容器的宽度钉在节点真实宽度上。
// 之前这里写死 minWidth:800px，节点被拉宽后容器还停在 800，
// 右边就空出一大片；窄的时候又被压成 shrink-to-fit，台词列被挤成一条缝。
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
    // 内容曾经溢出过会把 scrollLeft 顶到非 0（一点台词输入框浏览器就把它滚进来了），
    // 表头/序号列就被推到节点左边看不见、右边却空一片。这里每帧归零。
    if (el.scrollLeft) el.scrollLeft = 0;
}

// 节点宽度不许低于布局需求（台词列挤成一条缝的根源）
function applyNodeWidth(node) {
    if (!node || !node.size) return;
    if (node.size[0] < FIXED_WIDTH) {
        node.size[0] = FIXED_WIDTH;
        node.setSize([FIXED_WIDTH, node.size[1]]);
    }
    syncContainerWidth(node);
}

app.registerExtension({
    name: "FxAiScreenManager",
    beforeRegisterNodeDef: function(nodeType, nodeData, app) {
        if (nodeData.name !== "FxAiScreenManager") return;

        var onNodeCreated = nodeType.prototype.onNodeCreated;
        var onConfigure = nodeType.prototype.onConfigure;
        var onSerialize = nodeType.prototype.onSerialize;

        nodeType.prototype.onNodeCreated = function () {
            var r = onNodeCreated ? onNodeCreated.apply(this, arguments) : void 0;
            this.lines = [];

            this.linesDataWidget = null;
            for (var i = 0; i < this.widgets.length; i++) {
                var w = this.widgets[i];
                if (w && w.name === "lines_data") {
                    this.linesDataWidget = w;
                    //setTimeout(function(){
                    //    w.hidden = true;
                    //},0);
                    break;
                }
            }

            this.scrollContainer = document.createElement("div");
            this.scrollContainer.style.height = "100%";
            this.scrollContainer.style.overflowY = "auto";
            // 节点实在太窄时让内容横向滚动，而不是把台词列压成一条缝
            this.scrollContainer.style.overflowX = "auto";
            this.scrollContainer.style.margin = "5px 0";
            this.scrollContainer.style.paddingRight = CONTAINER_PADDING_RIGHT + "px";
            this.scrollContainer.style.boxSizing = "border-box";
            this.scrollContainer.style.position = "relative";
            this.scrollContainer.style.paddingBottom = "36px";

            this.addDOMWidget("lines_container", "container", this.scrollContainer);
            
            createHeader(this);

            var self = this;
            this.toolbar = document.createElement("div");
            this.toolbar.style.cssText = "display:flex;align-items:center;gap:6px;padding:4px 6px;box-sizing:border-box;position:fixed;left:0;right:0;bottom:0;background:var(--comfy-menu-bg,#1e1e1e);";

            var addBtn = document.createElement("button");
            addBtn.textContent = "➕ 添加新场景";
            addBtn.style.cssText = "padding:4px 10px;border:none;border-radius:4px;cursor:pointer;background:#4a86e8;color:#fff;";
            addBtn.onclick = function() { addLine(self); };
            this.toolbar.appendChild(addBtn);

            var batchBtn = document.createElement("button");
            batchBtn.textContent = "🖼️ 批量选择素材";
            batchBtn.title = "选择一个或多个素材，统一应用到所有场景";
            batchBtn.style.cssText = "padding:4px 10px;border:none;border-radius:4px;cursor:pointer;background:#2a9d3f;color:#fff;";
            batchBtn.onclick = function() { openBatchMaterial(self); };
            this.toolbar.appendChild(batchBtn);

            this.scrollContainer.appendChild(this.toolbar);

            if (this.lines.length === 0) {
                addLine(this);
            }

            this.size[0] = FIXED_WIDTH;
            this.setSize(this.computeSize());
            syncContainerWidth(this);

            this.onResize = function(size) {
                if (size[0] < FIXED_WIDTH) {
                    this.size[0] = FIXED_WIDTH;
                    this.setSize([FIXED_WIDTH, size[1]]);
                }
                // 节点被拖宽/拖窄都要立刻重排一次，否则内层容器还停在旧宽度
                syncContainerWidth(this);
            };

            return r;
        };

        // 每帧校一次宽度：侧边栏展开/收起、画布缩放、节点被拖，全部兜住。
        // 只做「比数字 + 必要时同步」，正常情况下零成本。
        var onDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            var r = onDrawForeground ? onDrawForeground.apply(this, arguments) : void 0;
            if (this.flags && this.flags.collapsed) return r;
            // 侧边栏一展开，外部会把节点挤窄 → 这里立刻顶回最小宽度，
            // 否则内层容器跟着缩，台词列就被压成一条缝
            applyNodeWidth(this);
            return r;
        };

        nodeType.prototype.onConfigure = function (o) {
            var r = onConfigure ? onConfigure.apply(this, arguments) : void 0;
            if (!o || !o.widgets_values) return r;

            // 老工作流里可能存着更窄的节点，加载后统一顶到最小宽度再排
            var self = this;
            setTimeout(function () { applyNodeWidth(self); }, 0);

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
                    while (this.lines.length > 0) {
                        removeLine(this, this.lines[0]);
                    }
                    for (var j = 0; j < list.length; j++) {
                        var item = list[j];
                        var duration = 10;
                        var text = "";
                        var imgStr = "";
                        var relay = false;
                        
                        if (Array.isArray(item)) {
                            duration = Number(item[0]) || 10;
                            text = item[1] || "";
                            if (item.length >= 3) imgStr = String(item[2] || "");
                            // 兼容旧格式（图片在索引4）：适配旧数据
                            if (item.length >= 5 && !imgStr) imgStr = String(item[4] || "");
                            // 第 4 项 = 本场景续接勾选；旧数据这里是图片路径，只认布尔/0/1
                            if (item.length >= 4) {
                                var raw = item[3];
                                if (raw === true || raw === false || raw === 1 || raw === 0 ||
                                    raw === "1" || raw === "0" || raw === "true" || raw === "false") {
                                    relay = (raw === true || raw === 1 || raw === "1" || raw === "true");
                                }
                            }
                        } else {
                            text = item || "";
                        }
                        addLine(this, text, duration, imgStr, relay);
                    }
                }
            } catch (e) {
                console.error("FxAiMultiLineText: 加载数据失败", e);
            }

            return r;
        };

        nodeType.prototype.onSerialize = function (o) {
            o = o || {};
            o.widgets_values = o.widgets_values || [];

            if (this.linesDataWidget && this.lines) {
                var values = [];
                for (var i = 0; i < this.lines.length; i++) {
                    values.push([
                        this.lines[i].duration,
                        this.lines[i].value,
                        this.lines[i].imgStr,
                        this.lines[i].relay ? 1 : 0,
                    ]);
                }
                var json = JSON.stringify(values);
                this.linesDataWidget.value = json;

                var found = false;
                for (var i = 0; i < o.widgets_values.length; i++) {
                    var w = o.widgets_values[i];
                    if (w && w.name === "lines_data") {
                        w.value = json;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    o.widgets_values.push({ name: "lines_data", value: json });
                }
            }
            return onSerialize ? onSerialize.apply(this, arguments) : o;
        };
    },
});

function openBatchMaterial(node) {
    FxAiCharacterAssetsSelector("").then(function (val) {
        if (val === undefined || val === null || val === "") return;
        for (var i = 0; i < node.lines.length; i++) {
            var line = node.lines[i];
            line.imgStr = String(val);
            if (line.renderMaterialBox) line.renderMaterialBox();
        }
        updateHidden(node);
    });
}

function createHeader(node) {
    var header = document.createElement("div");
    header.style.display = "flex";
    header.style.flexWrap = "nowrap";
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
        { text: "场景", width: COL_NUM },
        // 跟下面输入框实宽对齐（60 + 左右 padding 12 + 边框 2）
        { text: "时长(秒)", width: COL_DURATION },
        // 容得下「场景续接」四个字，下面勾选框同步宽才对齐
        { text: "场景续接", width: COL_RELAY },
        { text: "素材", width: COL_MATERIAL },
        // 表头比行少两个 gap（行里 ↑↓✕ 是三个独立格子），负外边距抵消掉这点差，
        // 让「操作」表头正对第一个 ↑ 按钮
        { text: "提示词", flex: 1, marginRight: -COL_GAP * 2 },
        { text: "操作", width: COL_OPS }
    ];

    for (var m = 0; m < labels.length; m++) {
        var item = labels[m];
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
    }

    node.scrollContainer.appendChild(header);
}

function addLine(node, defaultValue, defaultDuration, defaultImgStr, defaultRelay) {
    if (defaultValue === undefined) defaultValue = "";
    if (defaultDuration === undefined) defaultDuration = 10;
    if (defaultImgStr === undefined) defaultImgStr = "";
    if (defaultRelay === undefined) defaultRelay = false;

    var idx = node.lines.length;
    var row = document.createElement("div");
    row.style.display = "flex";
    row.style.flexWrap = "nowrap";
    row.style.alignItems = "flex-start";
    row.style.gap = COL_GAP + "px";
    row.style.width = "100%";
    // 钉住最小宽度：容器再窄也不许把台词列挤成一条缝，宁可横向滚动
    row.style.minWidth = ROW_MIN_WIDTH + "px";
    row.style.marginBottom = "8px";
    row.style.boxSizing = "border-box";

    var lineNumLabel = document.createElement("span");
    lineNumLabel.textContent = (idx + 1) + ".";
    lineNumLabel.style.minWidth = COL_NUM + "px";
    lineNumLabel.style.textAlign = "center";
    lineNumLabel.style.color = "var(--fg-color)";
    lineNumLabel.style.opacity = "0.7";
    lineNumLabel.style.fontFamily = "monospace";
    lineNumLabel.style.fontSize = "12px";
    lineNumLabel.style.lineHeight = "1.5";
    lineNumLabel.style.marginTop = "6px";
    lineNumLabel.style.flexShrink = "0";

    var durationInput = document.createElement("input");
    durationInput.type = "number";
    durationInput.min = "0.1";
    durationInput.step = "0.1";
    durationInput.placeholder = "秒";
    durationInput.style.width = "60px";
    durationInput.style.height = "28px";
    durationInput.style.padding = "0 6px";
    durationInput.style.borderRadius = "4px";
    durationInput.style.border = "1px solid var(--comfy-menu-border-color)";
    durationInput.style.backgroundColor = "var(--comfy-input-bg)";
    durationInput.style.color = "var(--fg-color)";
    durationInput.style.textAlign = "center";
    durationInput.style.flexShrink = "0";
    durationInput.style.marginTop = "2px";
    durationInput.value = defaultDuration;

    // 场景续接：勾在接缝的前一段上（勾第 1 行 = 第 1 段与第 2 段之间要续）
    var relayBox = document.createElement("label");
    relayBox.title = "场景续接：勾上=本段与下一段之间接上（存本段末尾续帧给下一段）；不勾=断开，删除本段本该留的接点，下一段硬切。\n勾在接缝的前一段上：要让第 1 段接第 2 段，就勾第 1 行，不用勾第 2 行。";
    relayBox.style.cssText = "width:60px;min-height:28px;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:2px;cursor:pointer;";

    var relayInput = document.createElement("input");
    relayInput.type = "checkbox";
    relayInput.checked = !!defaultRelay;
    relayInput.style.cssText = "width:16px;height:16px;cursor:pointer;accent-color:#4a86e8;margin:0;";
    relayBox.appendChild(relayInput);

    // 素材缩略图区：flex 换行网格（每行 4 张图 + "＋"），点击打开图片多选选择器，每张可删除
    var materialBox = document.createElement("div");
    materialBox.style.width = COL_MATERIAL + "px";
    // 用 flex-basis 钉死，别让 flex 把它当弹性项压扁
    materialBox.style.flex = "0 0 " + COL_MATERIAL + "px";
    materialBox.style.minWidth = COL_MATERIAL + "px";
    materialBox.style.minHeight = "94px";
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

    async function fetchCharactersByAvatars(avatars) {
        try {
            var resp = await fetch(api.apiURL("/fxai/characters/by_avatars"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ avatars: avatars })
            });
            var data = await resp.json();
            return data.characters || {};
        } catch (err) {
            return {};
        }
    }

    function openMaterialSelector(item) {
        var initStr = (item.imgStr === undefined || item.imgStr === null) ? "" : String(item.imgStr);
        return FxAiCharacterAssetsSelector(initStr).then(function (val) {
            if (val !== undefined) {
                item.imgStr = String(val);
            }
        });
    }

    // 渲染列缩略图 + 序号角标 + 删除角 + 声音标号
    function renderMaterialBox() {
        materialBox.innerHTML = "";
        var imgs = (item.imgStr || "").split(",").map(function (s) { return s.trim(); }).filter(function (s) { return s !== ""; });
        if (imgs.length === 0) {
            var tip = document.createElement("span");
            tip.textContent = "＋ 选择素材";
            tip.style.cssText = "color:#999;font-size:12px;padding:30px 8px;display:block;text-align:center;";
            materialBox.appendChild(tip);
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
            wrap.setAttribute("data-path", path);

            var img = document.createElement("img");
            img.style.width = "90px";
            img.style.height = "90px";
            img.style.objectFit = "cover";
            img.style.display = "block";
            img.style.borderRadius = "4px";
            img.style.border = "1px solid var(--comfy-menu-border-color)";
            img.onerror = function () { img.style.opacity = "0.3"; };
            if (sub && fname) {
                img.src = api.apiURL("/fxai/image/v2/preview?subdir=" + encodeURIComponent(sub) + "&filename=" + encodeURIComponent(fname));
            }

            var numTag = document.createElement("div");
            numTag.textContent = index + 1;
            numTag.style.cssText = "position:absolute;top:0;left:0;width:18px;height:18px;background:rgba(0,0,0,0.6);color:#fff;font-size:11px;text-align:center;line-height:18px;border-radius:0 0 4px 0;z-index:2;";

            var delBtn = document.createElement("div");
            delBtn.textContent = "×";
            delBtn.style.cssText = "position:absolute;top:0;right:0;width:18px;height:18px;background:#f54242;color:#fff;text-align:center;line-height:18px;font-size:13px;cursor:pointer;z-index:3;border-radius:0 0 0 4px;";
            delBtn.onmousedown = function (e) { e.stopPropagation(); };
            delBtn.onclick = function (e) {
                e.stopPropagation();
                var arr = (item.imgStr || "").split(",").map(function (s) { return s.trim(); }).filter(function (s) { return s !== ""; });
                arr.splice(index, 1);
                item.imgStr = arr.join(",");
                renderMaterialBox();
                updateHidden(node);
            };

            wrap.appendChild(img);
            wrap.appendChild(numTag);
            wrap.appendChild(delBtn);

            var picLabel = document.createElement("input");
            picLabel.type = "text";
            picLabel.value = "<Picture " + (index + 1) + ">";
            picLabel.title = "双击选中便于复制（对应第 " + (index + 1) + " 张素材）";
            picLabel.style.cssText = "width:100%;height:16px;box-sizing:border-box;margin-top:3px;padding:0 2px;font-size:10px;text-align:center;color:var(--fg-color);background:var(--comfy-input-bg);border:1px solid var(--comfy-menu-border-color);border-radius:3px;";
            picLabel.onclick = function (e) { e.stopPropagation(); };
            picLabel.onmousedown = function (e) { e.stopPropagation(); };
            picLabel.onfocus = function () { picLabel.select(); };
            wrap.appendChild(picLabel);

            var audioLabel = document.createElement("input");
            audioLabel.type = "text";
            audioLabel.className = "fxai-screen-audio-label";
            audioLabel.readOnly = true;
            audioLabel.title = "双击选中便于复制（对应第 " + (index + 1) + " 张素材的声音）";
            audioLabel.style.cssText = "width:100%;height:16px;box-sizing:border-box;margin-top:3px;padding:0 2px;font-size:10px;text-align:center;color:#f0a52b;background:var(--comfy-input-bg);border:1px solid var(--comfy-menu-border-color);border-radius:3px;display:none;";
            audioLabel.onclick = function (e) { e.stopPropagation(); };
            audioLabel.onmousedown = function (e) { e.stopPropagation(); };
            audioLabel.onfocus = function () { audioLabel.select(); };
            wrap.appendChild(audioLabel);

            materialBox.appendChild(wrap);
        });

        // 按声音顺序编号：只有匹配到角色且角色配有声音的素材才累加 <audio N>
        fetchCharactersByAvatars(imgs).then(function (characters) {
            var audioSeq = 0;
            materialBox.querySelectorAll("[data-path]").forEach(function (box) {
                var char = characters[box.getAttribute("data-path")];
                if (char && char.voice) {
                    audioSeq++;
                    var label = box.querySelector(".fxai-screen-audio-label");
                    if (label) {
                        label.value = "<Audio " + audioSeq + ">" + (char.name ? " " + char.name : "");
                        label.style.display = "block";
                    }
                }
            });
        });

        // 追加"+"：未超过 8 张可继续添加（高度对齐图片高度）
        if (imgs.length < 8) {
            var plus = document.createElement("div");
            plus.textContent = "＋";
            plus.style.cssText = "width:90px;height:90px;border:1px dashed #555;border-radius:4px;display:flex;align-items:center;justify-content:center;color:#999;font-size:22px;flex-shrink:0;background:transparent;margin-top:0;";
            materialBox.appendChild(plus);
        }
    }

    var textarea = document.createElement("textarea");
    textarea.placeholder = "输入台词...";
    // 唯一的弹性列：基准 240、最窄 200，剩下的宽度全给它
    textarea.style.flex = "1 1 240px";
    textarea.style.minWidth = COL_LINE_MIN + "px";
    textarea.style.width = "0";
    textarea.style.minHeight = "109px";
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

    var upBtn = document.createElement("button");
    upBtn.textContent = "↑";
    upBtn.title = "上移此行";
    upBtn.style.width = "25px";
    upBtn.style.height = "25px";
    upBtn.style.borderRadius = "4px";
    upBtn.style.border = "none";
    upBtn.style.cursor = "pointer";
    upBtn.style.fontWeight = "bold";
    upBtn.style.backgroundColor = "#4a86e8";
    upBtn.style.color = "#fff";
    upBtn.style.flexShrink = "0";
    upBtn.style.marginTop = "2px";

    var downBtn = document.createElement("button");
    downBtn.textContent = "↓";
    downBtn.title = "下移此行";
    downBtn.style.width = "25px";
    downBtn.style.height = "25px";
    downBtn.style.borderRadius = "4px";
    downBtn.style.border = "none";
    downBtn.style.cursor = "pointer";
    downBtn.style.fontWeight = "bold";
    downBtn.style.backgroundColor = "#4a86e8";
    downBtn.style.color = "#fff";
    downBtn.style.flexShrink = "0";
    downBtn.style.marginTop = "2px";

    var delBtn = document.createElement("button");
    delBtn.textContent = "✕";
    delBtn.title = "删除此行";
    delBtn.style.width = "25px";
    delBtn.style.height = "25px";
    delBtn.style.borderRadius = "4px";
    delBtn.style.border = "none";
    delBtn.style.cursor = "pointer";
    delBtn.style.fontWeight = "bold";
    delBtn.style.backgroundColor = "#c52222";
    delBtn.style.color = "#fff";
    delBtn.style.flexShrink = "0";
    delBtn.style.marginTop = "2px";

    row.appendChild(lineNumLabel);
    row.appendChild(durationInput);
    row.appendChild(relayBox);
    row.appendChild(materialBox);
    row.appendChild(textarea);
    row.appendChild(upBtn);
    row.appendChild(downBtn);
    row.appendChild(delBtn);
    node.scrollContainer.insertBefore(row, node.toolbar);

    var item = {
        textarea: textarea,
        durationInput: durationInput,
        relayInput: relayInput,
        upBtn: upBtn,
        downBtn: downBtn,
        row: row,
        value: defaultValue,
        duration: defaultDuration,
        imgStr: defaultImgStr,
        relay: !!defaultRelay,
        label: lineNumLabel,
        renderMaterialBox: renderMaterialBox
    };
    node.lines.push(item);

    renderMaterialBox();

    relayInput.addEventListener("change", function() {
        item.relay = !!relayInput.checked;
        updateHidden(node);
    });

    textarea.addEventListener("input", function() {
        item.value = textarea.value;
        updateHidden(node);
    });

    durationInput.addEventListener("input", function() {
        var val = parseFloat(durationInput.value) || 10;
        if (val < 0.1) val = 0.1;
        durationInput.value = val;
        item.duration = val;
        updateHidden(node);
    });

    upBtn.onclick = function() {
        moveLine(node, item, -1);
    };

    downBtn.onclick = function() {
        moveLine(node, item, 1);
    };

    delBtn.onclick = function() {
        removeLine(node, item);
    };

    setTimeout(function() {
        node.scrollContainer.scrollTop = node.scrollContainer.scrollHeight;
    }, 10);

    updateHidden(node);
}

function moveLine(node, item, dir) {
    var index = -1;
    for (var i = 0; i < node.lines.length; i++) {
        if (node.lines[i] === item) {
            index = i;
            break;
        }
    }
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
        if (node.lines[i] !== item) {
            newLines.push(node.lines[i]);
        }
    }
    node.lines = newLines;
    refreshLineNumbers(node);
    updateHidden(node);
}

function updateHidden(node) {
    if (!node.linesDataWidget) return;

    var values = [];
    for (var i = 0; i < node.lines.length; i++) {
        values.push([
            node.lines[i].duration,
            node.lines[i].value,
            node.lines[i].imgStr,
            node.lines[i].relay ? 1 : 0
        ]);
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