# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""
凤希AI 循环节点
===============

循环能力由本包自己实现，`class_type` 一律用本文件里的节点名，没有别名兼容层。

ComfyUI 的循环不是「跳回上一行」，而是节点在执行时返回
`{"result": ..., "expand": 子图}` —— ComfyUI 把这份子图挂到当前执行流上继续跑。
所以 for 循环的实质是：`结束节点` 每跑一次，就把「自己 + 循环体」重新展开一份，
把 index+1 传进去，直到 index 追上 total。展开的层数 = 循环次数，靠 ComfyUI
自己的执行队列递归，不占 Python 栈。

关键约定（工作流按**位置**填 `widgets_values`，控件顺序与个数都不能随意调）：

- `flow` 用 `rawLink`，拿到的是**未解析的链接** `[node_id, slot]`，不是执行结果。
  结束节点靠 `flow[0]` 找到自己的开始节点，再从 dynprompt 里读它的 total。
- `initial_value0` 是内部状态位（存循环索引），放在 `hidden` 里，前端看不到；
  `initial_value1..19` 才是用户能接的循环变量，共 20 个槽位。
- `start_index`（开始索引）只挪「序号」的起点，不改变「跑几轮」：序号 = 开始索引 +
  第几轮。循环索引从 base（连续模式 = 开始索引、指定模式 = 0）起步，所以结束节点的
  续跑条件是 `循环索引 + 1 < 上界`（指定模式上界 = 序号个数，连续模式 = 循环次数 +
  开始索引）。开始索引为 0 时，循环索引从 0 起、循环轮数不变。
- 输出槽位：slot0=`flow`、slot1=`index`（对外「实际索引」）、slot2..20=`value1..19`、
  slot21=`循环索引`（内部递推位，前端不显示、不对外输出）。
- `index`（实际索引）输出真实索引：非指定模式 = 开始索引 + 第几轮（与老版一致），
  指定模式 = 指定序号表查到的值。`循环索引` 保持连续，指定模式 0..N-1、
  连续模式与「实际索引」相同，供结束节点递推 +1；不能用实际索引递推，
  否则指定序号时 1,4,5 会被递推成 2,5,6，循环跑偏。
- 循环次数为 0 时，开始节点把每个 value 输出换成 `ExecutionBlocker`，
  循环体（含里面的保存节点）整个不执行，结束节点把初值原样透传出去。

本文件只放循环节点；逻辑运算、资源清理、图像工具、LoRA 名选择已按职责拆到
fxai_logic_utils / fxai_release_resources / fxai_image_tools / fxai_lora_loader。

本文件里的节点：
    FxAiForLoopStart / FxAiForLoopEnd        计数循环
    FxAiWhileLoopStart / FxAiWhileLoopEnd    条件循环（for 循环内部用它递归）
"""
from comfy_execution.graph_utils import ExecutionBlocker, GraphBuilder, is_link

MAX_FLOW_NUM = 20
ANY = "*"

# 结束类节点的 class_type：递归展开时要把它们排除在「循环体」之外，
# 否则每层都会把上一层结束节点当成循环体的一部分再展开一遍。
_LOOP_END_TYPES = {
    "FxAiForLoopEnd", "FxAiWhileLoopEnd",
}


def _parse_指定序号(raw):
    """把「指定序号」(1 基, 逗号分隔, 如 "2,5,6") 解析成 0 基真实索引列表。

    - -1 / 空：不指定，走原来的「开始索引 + 循环次数」连续模式。
    - 越界负数、非数字跳过；去重但保持填写顺序（生成顺序 = 填写顺序）。
    - 不设上限：循环节点不需要知道总数，交给下游节点自然回卷。
    """
    if isinstance(raw, (list, tuple)):
        return []
    text = str(raw or "").strip()
    if text in ("", "-1", "－1"):
        return []
    out, seen = [], set()
    for token in text.replace("，", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            no = int(token)
        except ValueError:
            print(f"[凤希AI] 循环：指定序号跳过非法值「{token}」")
            continue
        idx = no - 1
        if idx < 0:
            print(f"[凤希AI] 循环：指定序号 {no} 小于 1，已跳过")
            continue
        if idx in seen:
            continue
        seen.add(idx)
        out.append(idx)
    return out


# ---------------------------------------------------------------------------
# 计数循环
# ---------------------------------------------------------------------------
class FxAiForLoopStart:
    """循环开始。flow 给结束节点认，index（实际索引）直接输出真实索引（指定模式查表后的值）。"""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "total": ("INT", {
                    "default": 1, "min": 0, "max": 100000, "step": 1,
                    "tooltip": "循环次数。0 = 一次都不跑，循环体(含里面的保存节点)全部不执行，"
                               "结束节点直接把下面的初值原样输出。\n"
                               "指定序号填入大于 0 的有效序号时本项无效，改按序号个数生成。",
                }),
                "start_index": ("INT", {
                    "default": 0, "min": -1000000, "max": 1000000, "step": 1,
                    "tooltip": "开始索引，序号的起点。序号 = 开始索引 + 第几轮(第一轮就是开始索引本身)。\n"
                               "循环次数只决定跑几轮，不受开始索引影响。\n"
                               "指定序号填入大于 0 的有效序号时本项无效，改由序号列表决定实际索引。",
                }),
            },
            "optional": {
                **{f"initial_value{i}": (ANY, {}) for i in range(1, MAX_FLOW_NUM)},
                # 指定序号：1 基逗号分隔，只跑写明的这几轮。放在 optional 末尾，
                # 老工作流缺这个 widget 时按 default "-1" 走原来的连续模式。
                "指定序号": ("STRING", {
                    "default": "-1", "multiline": False,
                    "tooltip": "基数为 1(从 1 开始数)，逗号分隔如 2,5,6；-1/留空=连续生成。\n"
                               "填入大于 0 的有效序号后，只按序号列表生成，此时「循环次数」与「开始索引」无效；"
                               "0 和非法值会跳过，全部无效则回落连续模式。",
                }),
            },
            "hidden": {
                # index 是内部状态，递归时由结束节点回填，不给前端显示
                "initial_value0": (ANY,),
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }
        return inputs

    RETURN_TYPES = ("FLOW_CONTROL", "INT") + (ANY,) * (MAX_FLOW_NUM - 1) + ("INT",)
    RETURN_NAMES = ("flow", "index") + tuple(f"value{i}" for i in range(1, MAX_FLOW_NUM)) + ("循环索引",)
    FUNCTION = "for_loop_start"
    CATEGORY = "凤希AI/循环"

    def for_loop_start(self, total, start_index=0, 指定序号="-1", prompt=None, extra_pnginfo=None, unique_id=None, **kwargs):
        # 指定序号（1 基）→ 0 基真实索引；非指定模式为空列表，行为与原来完全一致。
        indices = _parse_指定序号(指定序号)
        # 指定模式：循环索引从 0 起，循环次数 = 序号个数；total / start_index 都不再参与。
        base = 0 if indices else (0 if start_index is None else int(start_index))
        count = len(indices) if indices else total

        # 内部状态位 initial_value0 存的是「循环索引」，第一轮没有回填值，就从 base 起步
        i = kwargs.get("initial_value0", None)
        if i is None:
            i = base

        if count <= 0:
            # 零次循环：把 value 输出全部 block 掉，循环体里的节点一个都不跑
            return tuple(["stub"] + [ExecutionBlocker(None)] * (MAX_FLOW_NUM + 1))

        # index 直接输出实际索引：指定模式查表，非指定模式=开始索引+第几轮（老工作流照旧）。
        if indices:
            当前序号 = indices[i] if 0 <= i < len(indices) else i
            print(f"[凤希AI] 循环：第 {i + 1}/{len(indices)} 轮 → 场景 {当前序号 + 1}")
        else:
            当前序号 = i

        graph = GraphBuilder()
        initial_values = {f"initial_value{n}": kwargs.get(f"initial_value{n}", None)
                          for n in range(1, MAX_FLOW_NUM)}
        # 计数循环就是「条件恒真的 while」：condition 传 count，靠结束节点递增循环索引
        graph.node("FxAiWhileLoopStart", condition=count, initial_value0=i, **initial_values)
        outputs = [kwargs.get(f"initial_value{n}", None) for n in range(1, MAX_FLOW_NUM)]
        return {
            "result": tuple(["stub", 当前序号] + outputs + [i]),
            "expand": graph.finalize(),
        }


class FxAiForLoopEnd:
    """循环结束。把「循环索引 + 1」和本轮算出来的值喂回开始节点。

    递推读开始节点的「循环索引」槽（指定模式连续 0..N-1，连续模式从开始索引起），
    跑完的条件是 `循环索引 + 1 < 上界`；
    指定模式上界为序号个数，非指定模式上界为 `循环次数 + 开始索引`。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flow": ("FLOW_CONTROL", {"rawLink": True}),
            },
            "optional": {
                f"initial_value{i}": (ANY, {"rawLink": True})
                for i in range(1, MAX_FLOW_NUM)
            },
            "hidden": {
                "dynprompt": "DYNPROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = (ANY,) * (MAX_FLOW_NUM - 1)
    RETURN_NAMES = tuple(f"value{i}" for i in range(1, MAX_FLOW_NUM))
    FUNCTION = "for_loop_end"
    CATEGORY = "凤希AI/循环"

    def for_loop_end(self, flow, dynprompt=None, extra_pnginfo=None, unique_id=None, **kwargs):
        graph = GraphBuilder()
        start_id = flow[0]
        start_node = dynprompt.get_node(start_id)
        start_inputs = start_node["inputs"]

        if start_node["class_type"] != "FxAiForLoopStart":
            raise RuntimeError(
                f"[凤希AI] 循环：flow 接的不是循环开始节点（{start_node['class_type']}），"
                f"检查是不是把 flow 连错了"
            )

        total = start_inputs["total"]
        # 序号从开始索引起步，所以「跑完」的上界是 循环次数 + 开始索引。
        # 没有这个控件时读不到，按 0 处理。
        start_index = start_inputs.get("start_index", 0)
        if start_index is None:
            start_index = 0
        # 指定序号：从开始节点读 widget 字符串解析真实索引列表。
        # 指定模式下循环索引从 0 起、上界 = 序号个数，total / start_index 都不再参与。
        indices = _parse_指定序号(start_inputs.get("指定序号", "-1"))
        # 循环 0 次时用这些初值当结果
        skipped = {f"initial_value{i}": start_inputs.get(f"initial_value{i}", None)
                   for i in range(1, MAX_FLOW_NUM)}

        # total 是手填的常数：这里就能判断出「不跑」。
        # 直接返回 Blocker 而不是透传初值 —— 初值多半是 None（循环变量第一次用），
        # 透传下去下游会拿 None 报错；Blocker 让整条下游静默跳过。
        # 指定模式不看 total，即使 total<=0 也照指定序号跑。
        if not indices and not is_link(total) and total <= 0:
            return tuple(ExecutionBlocker(None) for _ in range(MAX_FLOW_NUM - 1))

        # 递推用「循环索引」(slot 21)，不能用 index(slot 1)：index 是对外的实际索引，
        # 指定序号时 1,4,5 若拿来 +1 会递推成 2,5,6，越跑越偏。
        nxt = graph.node("FxAiMathInt", a=[start_id, 21], b=1, operation="add")
        if indices:
            # 指定模式：循环索引 0..N-1 共 N 轮，上界就是序号个数。
            stop = len(indices)
        elif is_link(total) or is_link(start_index):
            stop = graph.node("FxAiMathInt", a=total, b=start_index, operation="add").out(0)
        else:
            stop = total + start_index
        cond = graph.node("FxAiCompare", a=nxt.out(0), b=stop, comparison="a < b")
        values = {f"initial_value{i}": kwargs.get(f"initial_value{i}", None)
                  for i in range(1, MAX_FLOW_NUM)}
        close = graph.node("FxAiWhileLoopEnd", flow=flow, condition=cond.out(0),
                           initial_value0=nxt.out(0), **values)
        outputs = [close.out(i) for i in range(1, MAX_FLOW_NUM)]

        # total 是连线进来的：跑不跑要等执行到才知道，用 lazy 的 ifElse 二选一。
        # 没选中的那个分支（被 block 的循环体）根本不会被求值，所以不会报错。
        # 指定模式以序号个数为准，total 连线不再决定跑不跑，跳过这一层。
        if is_link(total) and not indices:
            runs = graph.node("FxAiCompare", a=total, b=0, comparison="a > b")
            for i in range(1, MAX_FLOW_NUM):
                fallback = skipped[f"initial_value{i}"]
                if fallback is None:
                    continue
                outputs[i - 1] = graph.node("FxAiIfElse", 条件=runs.out(0),
                                            为真=close.out(i),
                                            为假=fallback).out(0)

        return {
            "result": tuple(outputs),
            "expand": graph.finalize(),
        }


# ---------------------------------------------------------------------------
# 条件循环（for 循环的底座，也能单独用）
# ---------------------------------------------------------------------------
class FxAiWhileLoopStart:
    """条件循环开始。condition 为假时 value 输出全部 block，循环体不执行。"""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "condition": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "为真才跑这一轮。接结束节点的条件输出，或自己接一个比较节点。",
                }),
            },
            "optional": {},
        }
        for i in range(MAX_FLOW_NUM):
            inputs["optional"][f"initial_value{i}"] = (ANY,)
        return inputs

    RETURN_TYPES = ("FLOW_CONTROL",) + (ANY,) * MAX_FLOW_NUM
    RETURN_NAMES = ("flow",) + tuple(f"value{i}" for i in range(MAX_FLOW_NUM))
    FUNCTION = "while_loop_open"
    CATEGORY = "凤希AI/循环"

    def while_loop_open(self, condition, **kwargs):
        values = []
        for i in range(MAX_FLOW_NUM):
            v = kwargs.get(f"initial_value{i}", None)
            values.append(v if condition else ExecutionBlocker(None))
        return tuple(["stub"] + values)


class FxAiWhileLoopEnd:
    """条件循环结束。condition 为真就把「自己 + 循环体」再展开一份递归下去。"""

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "flow": ("FLOW_CONTROL", {"rawLink": True}),
                "condition": ("BOOLEAN", {}),
            },
            "optional": {},
            "hidden": {
                "dynprompt": "DYNPROMPT",
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }
        for i in range(MAX_FLOW_NUM):
            inputs["optional"][f"initial_value{i}"] = (ANY,)
        return inputs

    RETURN_TYPES = (ANY,) * MAX_FLOW_NUM
    RETURN_NAMES = tuple(f"value{i}" for i in range(MAX_FLOW_NUM))
    FUNCTION = "while_loop_close"
    CATEGORY = "凤希AI/循环"

    @staticmethod
    def _walk_upstream(node_id, dynprompt, upstream, parent_ids):
        """顺着输入往上走，收集「循环体」里有哪些节点。"""
        node = dynprompt.get_node(node_id)
        if "inputs" not in node:
            return
        for value in node["inputs"].values():
            if not is_link(value):
                continue
            parent_id = value[0]
            display_id = dynprompt.get_display_node_id(parent_id)
            class_type = dynprompt.get_node(display_id)["class_type"]
            if class_type not in _LOOP_END_TYPES:
                parent_ids.append(display_id)
            if parent_id not in upstream:
                upstream[parent_id] = []
                FxAiWhileLoopEnd._walk_upstream(parent_id, dynprompt, upstream, parent_ids)
            upstream[parent_id].append(node_id)

    @staticmethod
    def _attach_output_nodes(dynprompt, upstream, output_nodes, parent_ids):
        """循环体里的输出节点（SaveImage 等）也要算进 contained，否则整轮不保存。"""
        for parent_id in upstream:
            display_id = dynprompt.get_display_node_id(parent_id)
            for output_id, link in output_nodes.items():
                if link[0] in parent_ids and display_id == link[0] \
                        and output_id not in upstream[parent_id]:
                    if "." in parent_id:
                        parts = parent_id.split(".")
                        parts[-1] = output_id
                        upstream[parent_id].append(".".join(parts))
                    else:
                        upstream[parent_id].append(output_id)

    def _collect(self, node_id, upstream, contained):
        if node_id not in upstream:
            return
        for child in upstream[node_id]:
            if child not in contained:
                contained[child] = True
                self._collect(child, upstream, contained)

    def while_loop_close(self, flow, condition, dynprompt=None, extra_pnginfo=None,
                         unique_id=None, **kwargs):
        if not condition:
            return tuple(kwargs.get(f"initial_value{i}", None) for i in range(MAX_FLOW_NUM))

        this_node = dynprompt.get_node(unique_id)
        upstream = {}
        parent_ids = []
        self._walk_upstream(unique_id, dynprompt, upstream, parent_ids)
        parent_ids = list(set(parent_ids))

        prompts = dynprompt.get_original_prompt()
        from nodes import NODE_CLASS_MAPPINGS as ALL
        output_nodes = {}
        for nid, node in prompts.items():
            if "inputs" not in node:
                continue
            cls = ALL.get(node["class_type"])
            if cls is None or not getattr(cls, "OUTPUT_NODE", False):
                continue
            for v in node["inputs"].values():
                if is_link(v):
                    output_nodes[nid] = v

        graph = GraphBuilder()
        self._attach_output_nodes(dynprompt, upstream, output_nodes, parent_ids)
        contained = {}
        start_id = flow[0]
        self._collect(start_id, upstream, contained)
        contained[unique_id] = True
        contained[start_id] = True

        # 把循环体整块复制进子图：结束节点自己换成 Recurse，其余保持原 id
        for nid in contained:
            original = dynprompt.get_node(nid)
            graph.node(original["class_type"], "Recurse" if nid == unique_id else nid)
        for nid in contained:
            original = dynprompt.get_node(nid)
            node = graph.lookup_node("Recurse" if nid == unique_id else nid)
            node.set_override_display_id(nid)
            for key, value in original["inputs"].items():
                if is_link(value) and value[0] in contained:
                    node.set_input(key, graph.lookup_node(value[0]).out(value[1]))
                else:
                    node.set_input(key, value)

        new_start = graph.lookup_node(start_id)
        for i in range(MAX_FLOW_NUM):
            key = f"initial_value{i}"
            new_start.set_input(key, kwargs.get(key, None))

        recurse = graph.lookup_node("Recurse")
        return {
            "result": tuple(recurse.out(i) for i in range(MAX_FLOW_NUM)),
            "expand": graph.finalize(),
        }

