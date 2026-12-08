import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

function fetchFileList(subdir) {
    return new Promise(resolve => {
        const url = api.apiURL("/fxai/image/v2/list?subdir=" + encodeURIComponent(subdir));
        fetch(url)
            .then(resp => resp.ok ? resp.json() : { files: [] })
            .then(data => {
                const arr = data.files || [];
                arr.mtimes = data.mtimes || {};   // 文件名 → 真实修改时间
                resolve(arr);
            })
            .catch(() => resolve([]));
    });
}

window.FxAiImageAssetsSelector = function(selectStr) {
    return new Promise(resolve => {
        let selectedIndexes = [];
        let currentFileList = [];
        let currentSubdir = "sucai";

        // 遮罩
        const mask = document.createElement("div");
        mask.style.cssText = `
            position: fixed; inset: 0; z-index: 99999;
            background: rgba(0,0,0,0.85);
            display: flex; align-items: center; justify-content: center;
        `;
        document.body.appendChild(mask);

        // 弹窗
        const modal = document.createElement("div");
        modal.style.cssText = `
            width: 900px; max-width: 95vw;
            height: 750px; max-height: 90vh;
            background: #222; border-radius: 10px;
            padding: 20px; box-sizing: border-box;
            display: flex; flex-direction: column; gap: 16px;
        `;
        mask.appendChild(modal);

        // 标题 + 目录输入框
        const header = document.createElement("div");
        header.style.cssText = "display: flex; justify-content: space-between; align-items: center;";
        modal.appendChild(header);

        const title = document.createElement("div");
        title.textContent = "🖼️ 图片选择器（纯索引序号）";
        title.style.cssText = "font-size: 18px; color: #fff; font-weight: bold;";
        header.appendChild(title);

        // 目录输入框可正常输入
        const dirInput = document.createElement("input");
        dirInput.value = "sucai";
        dirInput.placeholder = "输入图片目录，默认 sucai";
        dirInput.style.cssText = `
            padding: 6px 12px; border-radius: 4px; background: #333; color: #fff;
            border: 1px solid #444; min-width: 200px; outline: none;
        `;
        header.appendChild(dirInput);

        // 切换目录
        const reloadDir = () => {
            currentSubdir = dirInput.value.trim();
            selectedIndexes = [];
            renderList();
            renderSelectedBar();
        };
        dirInput.onblur = reloadDir;
        dirInput.onkeydown = (e) => e.key === "Enter" && reloadDir();

        // 图片列表容器
        const listContainer = document.createElement("div");
        listContainer.style.cssText = `
            flex: 1; overflow-y: auto;
            display: flex; flex-wrap: wrap; gap: 6px;
            padding:4px; align-content:flex-start;
        `;
        modal.appendChild(listContainer);

        // 已选预览区
        const selectedWrap = document.createElement("div");
        selectedWrap.style.cssText = `
            min-height:86px; max-height:120px; overflow-x:auto; overflow-y:hidden;
            background:#2b2b2b; border-radius:6px; padding:10px;
            display:flex; gap:8px; align-items:center;
        `;
        modal.appendChild(selectedWrap);

        // 底部按钮
        const bottomBar = document.createElement("div");
        bottomBar.style.cssText = "display: flex; justify-content: flex-end; gap: 10px;";
        modal.appendChild(bottomBar);

        const btnCancel = document.createElement("button");
        btnCancel.textContent = "取消";
        btnCancel.style.cssText = `padding: 6px 16px; border: none; border-radius: 4px; background: #555; color: #fff; cursor: pointer;`;
        
        const btnConfirm = document.createElement("button");
        btnConfirm.textContent = "✅ 确认选择";
        btnConfirm.style.cssText = `padding: 6px 16px; border: none; border-radius: 4px; background: #4a8fff; color: #fff; cursor: pointer;`;
        
        bottomBar.append(btnCancel, btnConfirm);

        // 关闭窗口
        function close() { document.body.removeChild(mask); }
        btnCancel.onclick = () => { resolve(); close(); };
        
        // 确认返回序号
        btnConfirm.onclick = () => { 
            resolve(selectedIndexes.join(",")); 
            close(); 
        };
        
        mask.onclick = (e) => e.target === mask && close();

        // ==============================================
        // 下方已选图片：索引序号 放在 左上角
        // ==============================================
        function renderSelectedBar() {
            selectedWrap.innerHTML = "";
            if (selectedIndexes.length === 0) {
                selectedWrap.innerHTML = '<span style="color:#999;">暂无选中，点击图片添加</span>';
                return;
            }

            selectedIndexes.forEach(idx => {
                const file = currentFileList[idx];
                if (!file) return;
                const filename = file.filename || file;

                const item = document.createElement("div");
                item.style.cssText = `
                    width:70px; height:70px; position:relative;
                    border:2px solid #4a8fff; border-radius:4px;
                    flex-shrink:0; background:#111; overflow:hidden;
                `;

                const img = document.createElement("img");
                img.src = api.apiURL(`/fxai/image/v2/preview?subdir=${encodeURIComponent(currentSubdir)}&filename=${encodeURIComponent(filename)}&t=${(currentFileList.mtimes && currentFileList.mtimes[filename]) || Date.now()}&thumb=1`);
                img.style.cssText = "width:100%;height:100%;object-fit:cover;";

                // 索引序号 → 放在左上角
                const indexLabel = document.createElement("div");
                indexLabel.textContent = idx;
                indexLabel.style.cssText = `
                    position:absolute; top:0; left:0; width:24px; height:24px;
                    background:#4a8fff; color:#fff; font-size:14px; font-weight:bold;
                    display:flex; align-items:center; justify-content:center;
                    border-radius:0 0 4px 0;
                `;

                // 删除按钮
                const del = document.createElement("div");
                del.textContent = "×";
                del.style.cssText = `
                    position:absolute; top:0; right:0; width:18px; height:18px;
                    background:#f54242; color:#fff; font-size:14px; cursor:pointer;
                    text-align:center; line-height:18px;
                `;
                del.onclick = () => {
                    selectedIndexes = selectedIndexes.filter(i => i !== idx);
                    renderSelectedBar();
                    refreshImageSelectionUI();
                };

                item.append(img, indexLabel, del);
                selectedWrap.appendChild(item);
            });
        }

        // ==============================================
        // 只刷新选中边框，不刷新列表
        // ==============================================
        function refreshImageSelectionUI() {
            const items = listContainer.querySelectorAll(".img-item");
            items.forEach((el, index) => {
                const idxStr = String(index);
                const isSelected = selectedIndexes.includes(idxStr);
                el.style.border = isSelected ? "3px solid #4a8fff" : "3px solid transparent";
            });
        }

        // ==============================================
        // 渲染主图片列表
        // ==============================================
        function renderList() {
            listContainer.innerHTML = "";
            fetchFileList(currentSubdir).then(files => {
                currentFileList = files;
                
                files.forEach((file, index) => {
                    const filename = file.filename || file;
                    const imgIndex = index.toString();

                    const item = document.createElement("div");
                    item.className = "img-item";
                    item.style.cssText = `
                        width:128px; height:128px; position:relative; border-radius:6px;
                        overflow:hidden; cursor:pointer; border:3px solid transparent;
                    `;

                    const img = document.createElement("img");
                    img.src = api.apiURL(`/fxai/image/v2/preview?subdir=${encodeURIComponent(currentSubdir)}&filename=${encodeURIComponent(filename)}&t=${(currentFileList.mtimes && currentFileList.mtimes[filename]) || Date.now()}&thumb=1`);
                    img.style.cssText = "width:100%; height:100%; object-fit:cover;";

                    const tag = document.createElement("div");
                    tag.textContent = `索引：${imgIndex}`;
                    tag.style.cssText = `
                        position:absolute; bottom:0; left:0; padding:2px 8px;
                        background:rgba(0,0,0,0.7); color:#fff; font-size:12px;
                    `;

                    item.append(img, tag);
                    listContainer.appendChild(item);

                    // 点击切换选中
                    item.onclick = () => {
                        if (selectedIndexes.includes(imgIndex)) {
                            selectedIndexes = selectedIndexes.filter(i => i !== imgIndex);
                        } else {
                            selectedIndexes.push(imgIndex);
                        }
                        renderSelectedBar();
                        refreshImageSelectionUI();
                    };
                });
                refreshImageSelectionUI();
            });
        }

        // 初始化
        renderList();
        renderSelectedBar();
    });
};

// 注册插件
app.registerExtension({
    name: "FxAiImageSelectorIndex"
});