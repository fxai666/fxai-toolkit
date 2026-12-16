import re

_REF_RE = re.compile(r"<\s*(?:image|picture)\s*(\d+)\s*>", re.IGNORECASE)

_DEFAULT_FORMAT = "<Picture N>"

_LEGACY = {
    "千问2.1 <imageN>": "<imageN>",
    "MiniMax H3 <Picture N>": "<Picture N>",
    "qwen": "<imageN>",
    "h3": "<Picture N>",
}


def convert_refs(text, target_format=_DEFAULT_FORMAT):
    fmt = _LEGACY.get(target_format, target_format) or _DEFAULT_FORMAT

    def repl(m):
        return fmt.replace("N", m.group(1))

    return _REF_RE.sub(repl, text or "")


class FxAiImageRefFormatConvert:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "提示词": ("STRING", {"forceInput": True}),
                "目标格式": ("STRING", {"default": _DEFAULT_FORMAT}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("提示词",)
    FUNCTION = "convert"
    CATEGORY = "凤希AI/提示词"

    def convert(self, 提示词, 目标格式):
        return (convert_refs(提示词, 目标格式),)
