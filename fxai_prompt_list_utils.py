# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
"""多行提示词公共解析工具。

统一把「前端列表序列化出来的 JSON」解析成行数据，兼容以下形态：
  1. ["提示词A", "提示词B"]                —— 纯文本数组（旧前端写入格式）
  2. [["提示词A", "subdir/a.png,subdir/b.png"], ...] —— 带行内参考图的新格式
  3. [["提示词A", 15, 0], ...]             —— 场景管理器式多字段行
  4. {"提示词文本": "...", "素材": "..."}  —— 字典行
另外兼容「纯文本一行一条」的兜底输入（JSON 解析失败时）。
"""

import json


def _parse_raw_items(raw):
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            items = json.loads(s)
        except Exception:
            # JSON 解析失败：按纯文本一行一条兜底
            return s.splitlines()
        return items if isinstance(items, list) else []
    return []


def parse_prompt_rows(raw):
    """把各种形态的提示词数据解析为 [(提示词:str, 参考图路径串:str), ...]。

    保序、不丢空行；参考图路径串为逗号分隔的 subdir/filename，无图时为空串。
    """
    rows = []
    for item in _parse_raw_items(raw):
        text = ""
        images = ""
        if isinstance(item, (list, tuple)):
            if len(item) == 0:
                pass
            elif isinstance(item[0], (int, float)) and not isinstance(item[0], bool) and len(item) >= 2:
                # 场景管理器式多字段行：[时长, 提示词, ..., 图片索引]
                text = "" if item[1] is None else str(item[1])
            else:
                text = "" if item[0] is None else str(item[0])
                if len(item) >= 2 and item[1] is not None:
                    images = str(item[1])
        elif isinstance(item, dict):
            text = item.get("提示词文本")
            if text is None:
                text = item.get("text", "")
            for key in ("参考图", "素材", "图片路径", "images", "imgStr"):
                if item.get(key):
                    images = str(item[key])
                    break
        else:
            text = "" if item is None else str(item)
        rows.append((text, images))
    return rows


def parse_prompt_list(raw):
    """把各种形态的提示词数据解析为 list[str]（保序、不丢空行）。"""
    return [text for text, _ in parse_prompt_rows(raw)]


def join_prompt(head, body, tail):
    """拼接 通用提示词 + 正文 + 尾部通用提示词，全部按字符串处理。"""
    return f"{head or ''}{body or ''}{tail or ''}"


def preview_text(text, limit=30):
    """给界面/日志用的短预览：压平换行、超长截断加省略号。"""
    s = " ".join(str(text or "").split())
    if not s:
        return "（空）"
    return s if len(s) <= limit else s[:limit] + "…"


def parse_keyed_list(raw):
    """解析「序号 + 提示词」成对列表，返回 [(序号:int, 提示词:str), ...]。

    兼容形态：
      1. [[3, "文本"], [5, "文本"]]   —— 指定序号节点的前端写入格式
      2. ["文本A", "文本B"]           —— 纯文本数组，序号按位置补全（1 基：1、2、3…）
      3. [{"no":3,"text":"..."}]      —— 字典行
    同一序号重复时保留先出现的那条，顺序不变。
    """
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            items = json.loads(s)
        except Exception:
            items = s.splitlines()
    else:
        return []

    if not isinstance(items, list):
        return []

    out = []
    seen = set()
    for pos, item in enumerate(items):
        no = pos + 1
        text = ""
        if isinstance(item, (list, tuple)):
            if len(item) >= 2:
                try:
                    no = int(item[0])
                except (TypeError, ValueError):
                    no = pos + 1
                text = "" if item[1] is None else str(item[1])
            elif len(item) == 1:
                text = "" if item[0] is None else str(item[0])
        elif isinstance(item, dict):
            raw_no = item.get("序号", item.get("no", pos + 1))
            try:
                no = int(raw_no)
            except (TypeError, ValueError):
                no = pos + 1
            body = item.get("提示词文本")
            if body is None:
                body = item.get("text", "")
            text = "" if body is None else str(body)
        else:
            text = "" if item is None else str(item)

        if no in seen:
            continue
        seen.add(no)
        out.append((no, text))
    return out
