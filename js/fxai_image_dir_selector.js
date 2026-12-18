import { app } from "../../scripts/app.js";

/**
 * 图片目录选择节点：给「目录」文本框旁加一个「📁 选择目录」按钮，
 * 复用 FxAiFolderSelector("image") 弹窗，选中的目录名写回同一个 widget。
 * 手输仍然有效——按钮只是多一种选法。
 * 依赖 fxai_folder_selector.js 提供的 window.FxAiFolderSelector（同目录自动加载）。
 */
app.registerExtension({
    name: "FxAiImageDirSelector",
    nodeCreated(node) {
        if (node.comfyClass !== "FxAiImageDirSelector") return;

        // 找到「目录」文本 widget
        var dirWidget = null;
        for (var i = 0; i < node.widgets.length; i++) {
            if (node.widgets[i].name === "目录") { dirWidget = node.widgets[i]; break; }
        }
        if (!dirWidget) return;

        // 加一个 button widget，点击弹目录选择器（不参与序列化，不影响提示词/提交）
        node.addWidget("button", "📁 选择目录", null, function () {
            if (typeof window.FxAiFolderSelector !== "function") {
                console.error("[凤希AI] 目录选择器未加载（fxai_folder_selector.js）");
                return;
            }
            // 从 image 父级进入，列表框列出 image 下所有目录（含各子目录）；
            // 不拼当前值，避免钻进当前子目录内部列出「暂无子文件夹」。
            window.FxAiFolderSelector("image").then(function (result) {
                if (result !== undefined && result !== null) {
                    dirWidget.value = result;
                }
            });
        }, { serialize: false });
    },
});
