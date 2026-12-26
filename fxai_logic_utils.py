# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""凤希AI 逻辑 / 运算节点（从 fxai_loop.py 按职责拆出）。"""

import math

ANY = "*"

# ---------------------------------------------------------------------------
# 逻辑
# ---------------------------------------------------------------------------
_MATH_INT_OPS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a // b,
    "modulo": lambda a, b: a % b,
    "power": lambda a, b: a ** b,
}


class FxAiMathInt:
    """整数运算。循环里最常见的用法：index + 1。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "a": ("INT", {"default": 0, "min": -0xFFFFFFFFFFFFFFFF,
                              "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
                "b": ("INT", {"default": 0, "min": -0xFFFFFFFFFFFFFFFF,
                              "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
                "operation": (list(_MATH_INT_OPS), {
                    "default": "add",
                    "tooltip": "divide 是整除（向下取整），跟 Python // 一致。",
                }),
            },
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("INT",)
    FUNCTION = "calc"
    CATEGORY = "凤希AI/逻辑"

    def calc(self, a, b, operation):
        if operation == "divide" and b == 0:
            raise ValueError("[凤希AI] 整数运算：除数为 0，请改一个非零的 b")
        return (_MATH_INT_OPS[operation](a, b),)


_COMPARE_OPS = {
    "a == b": lambda a, b: a == b,
    "a != b": lambda a, b: a != b,
    "a < b": lambda a, b: a < b,
    "a > b": lambda a, b: a > b,
    "a <= b": lambda a, b: a <= b,
    "a >= b": lambda a, b: a >= b,
    "a > 0": lambda a, b: a > 0,
    "a <= 0": lambda a, b: a <= 0,
    "b > 0": lambda a, b: b > 0,
    "b <= 0": lambda a, b: b <= 0,
}


class FxAiCompare:
    """比较两个值，输出 BOOLEAN。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "a": (ANY, {}),
                "b": (ANY, {}),
                "comparison": (list(_COMPARE_OPS), {
                    "default": "a == b",
                    "tooltip": "后四项只看一个操作数（`a > 0` 这类），另一个接不接都行。",
                }),
            },
        }

    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("boolean",)
    FUNCTION = "compare"
    CATEGORY = "凤希AI/逻辑"

    def compare(self, a=0, b=0, comparison="a == b"):
        return (_COMPARE_OPS[comparison](a, b),)


_IFELSE_MISSING = object()  # 区分「端口未接线」与「已接线但尚未求值(None)」


class FxAiIfElse:
    """条件选择。没选中的那个分支是 lazy 的，不会被求值。

    这一点决定了「循环 0 次」能否优雅处理：被 block 的循环体挂在「为真」上，
    条件为假时它根本不会被拉起来执行。走到的分支没接线时，退回对应的「为真默认值」或「为假默认值」。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "条件": ("BOOLEAN", {"default": True,
                                  "tooltip": "为真只取「为真」分支，为假只取「为假」分支；未选中的分支不会执行。"}),
                "为真默认值": ("STRING", {"default": "", "multiline": False,
                                     "tooltip": "「为真」端口没接线或输出空时，输出这个输入框的值。"}),
                "为假默认值": ("STRING", {"default": "", "multiline": False,
                                     "tooltip": "「为假」端口没接线或输出空时，输出这个输入框的值。"}),
            },
            "optional": {
                "为真": (ANY, {"lazy": True, "tooltip": "条件为真时优先输出这个值；不接或输出空则用「为真默认值」。"}),
                "为假": (ANY, {"lazy": True, "tooltip": "条件为假时优先输出这个值；不接或输出空则用「为假默认值」。"}),
            },
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("任意",)
    FUNCTION = "pick"
    CATEGORY = "凤希AI/逻辑"

    @classmethod
    def check_lazy_status(cls, 条件=True, 为真默认值="", 为假默认值="", 为真=_IFELSE_MISSING, 为假=_IFELSE_MISSING):
        chosen = 为真 if 条件 else 为假
        if chosen is None:
            # 已接线但还没求值，向引擎请求该分支；未接线的分支绝不请求，交给对应默认值兜底
            return ["为真" if 条件 else "为假"]
        return []

    def pick(self, 条件=True, 为真默认值="", 为假默认值="", 为真=_IFELSE_MISSING, 为假=_IFELSE_MISSING):
        chosen = 为真 if 条件 else 为假
        if chosen is _IFELSE_MISSING or chosen is None:
            return (为真默认值 if 条件 else 为假默认值,)
        return (chosen,)

# ---------------------------------------------------------------------------
# 类型透传
# ---------------------------------------------------------------------------
class FxAiString:
    """字符串常量。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("STRING", {"default": "", "multiline": False})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("string",)
    FUNCTION = "passthrough"
    CATEGORY = "凤希AI/逻辑"

    def passthrough(self, value):
        return (value,)


# ---------------------------------------------------------------------------
# 公式计算
# ---------------------------------------------------------------------------
_MATH_NAMESPACE = {
    "abs": abs, "pow": pow, "round": round, "min": min, "max": max,
    "ceil": math.ceil, "floor": math.floor, "sqrt": math.sqrt,
    "exp": math.exp, "log": math.log, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "pi": math.pi, "e": math.e,
}


class FxAiSimpleMath:
    """按公式算一个数。公式里用 a / b / c 引用三个输入。

    支持 + - * / // % ** 与比较运算，函数见 _MATH_NAMESPACE。
    例：`(b*c)/a+0.8`、`ceil(a/b)`、`round(a*b, 2)`。

    同时给出 int / float / boolean 三个输出，接哪个都行 —— 布尔是「结果非 0」。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": ("STRING", {
                    "default": "", "multiline": False,
                    "tooltip": "数学公式，用 a / b / c 引用下面的三个输入。\n"
                               "例：(b*c)/a+0.8、ceil(a/b)、round(a*b, 2)",
                }),
            },
            "optional": {
                "a": (ANY, {}),
                "b": (ANY, {}),
                "c": (ANY, {}),
            },
        }

    RETURN_TYPES = ("INT", "FLOAT", "BOOLEAN")
    RETURN_NAMES = ("int", "float", "boolean")
    FUNCTION = "calc"
    CATEGORY = "凤希AI/逻辑"

    def calc(self, value, a=0, b=0, c=0):
        try:
            result = eval(str(value), {"__builtins__": {}},
                          {**_MATH_NAMESPACE, "a": a, "b": b, "c": c})
            return (int(result), float(result), int(result) != 0)
        except Exception as exc:
            print(f"⚠️[凤希AI] 公式：算不出来（{value}）：{exc}")
            return (0, 0.0, False)
