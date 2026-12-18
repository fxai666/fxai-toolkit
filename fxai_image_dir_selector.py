# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权
#
# 图片目录选择：一个可手输、可弹窗选择的目录名节点。
# 输出纯目录名 STRING，供「图片保存V1」「图片管理器V2」等节点的「目录」输入共用。
# 前端扩展（js/fxai_image_dir_selector.js）给本节点的「目录」widget 加一个
# 「📁 选择目录」按钮，复用 FxAiFolderSelector("image") 弹窗，选中后写回同一 widget。


class FxAiImageDirSelector:
    CATEGORY = "凤希AI/图片"
    FUNCTION = "passthrough"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "目录": ("STRING", {"default": "sucai", "multiline": False,
                                   "tooltip": "保存子目录名。可直接输入，也可点节点上的「📁 选择目录」按钮从现有图片目录里挑。"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("目录",)
    OUTPUT_NODE = False

    def passthrough(self, 目录):
        return ((目录 or "sucai").strip() or "sucai",)
