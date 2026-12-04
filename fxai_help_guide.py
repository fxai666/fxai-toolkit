# -*- coding: utf-8 -*-
"""凤希AI - 使用帮助节点（自包含）。

画布上的一块「新人指引牌」：把新手教程、工作流教程、全自动化教程、
极简发布几个入口做成按钮，全部渲染在前端扩展 fxai_help_guide.js 里。

和 FxAiBrandNotice 的分工：
  - FxAiBrandNotice：品牌 + 群号 + 下载 + 云端入口（"我们是谁、去哪下"）
  - FxAiHelpGuide  ：怎么用（"先看哪条视频、按什么顺序上手"）

两者都是无输入/无输出的展示节点，放启动页工作流里一起出现。
"""
from __future__ import annotations


class FxAiHelpGuide:
    VERSION = "1.0"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 隐藏标记：前端 JS 会藏起来；换按钮配置时用来对齐版本。
                "卡片版本": ("STRING", {"default": cls.VERSION}),
            }
        }

    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "noop"
    OUTPUT_NODE = True
    CATEGORY = "凤希AI/信息"

    def noop(self, 卡片版本=VERSION):
        return {"ui": {}}
