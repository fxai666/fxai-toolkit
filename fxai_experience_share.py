# -*- coding: utf-8 -*-
"""凤希AI - 经验分享节点（自包含展示）+ 文章列表本地接口。

和另外两个展示节点的分工：
  - FxAiBrandNotice    ：我们是谁、去哪下（品牌 + 群号 + 下载）
  - FxAiHelpGuide      ：怎么用（教程入口按钮）
  - FxAiExperienceShare：看经验（最新公众号干货文章，卡片 + 分页，点击跳原文）

数据来源：公众号已发表列表（技能包 wx_api.py publish-list），后端做 10 分钟缓存；
接口不可用时回退到随包 experience_articles.json。凭据全程留在后端，前端只拿到
标题 / 摘要 / 链接 / 日期，不接触 configid / appsecret / 登录态。
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aiohttp import web

_PKG_DIR = Path(__file__).resolve().parent
_FALLBACK_FILE = _PKG_DIR / "experience_articles.json"
_CACHE_TTL = 600  # 秒：公众号中转接口有频率限制，10 分钟内不重复拉
_CACHE = {"ts": 0.0, "articles": None, "source": "cache"}


# ---------------- 数据获取（后端专用，前端不可见） ----------------

def _load_fallback():
    """读随包兜底数据；文件缺失/损坏时返回空列表，不抛异常。"""
    try:
        data = json.loads(_FALLBACK_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _fetch_live(limit):
    """调公众号技能包拿最新已发表文章。成功返回 list[dict]，失败返回 None。"""
    script = Path.home() / ".workbuddy" / "skills" / "fxai-weixin-gzh-publisher" / "scripts" / "wx_api.py"
    if not script.is_file():
        return None
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"  # Windows 子进程输出强制 UTF-8，避免中文乱码
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "publish-list", "--count", str(limit)],
            cwd=str(script.parent), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=25,
        )
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        raw = data.get("articles") or []
        out = []
        for a in raw:
            out.append({
                "title": a.get("title") or "",
                "digest": a.get("digest") or "",
                "url": a.get("url") or "",
                "date": a.get("date") or "",
            })
        return out or None
    except Exception:
        return None


async def articles_latest_api(request):
    """GET /fxai/articles/latest?limit=20

    返回 {ok, articles:[{title,digest,url,date}], source, updated, note}
    source = live（实时公众号） / cache（10 分钟内缓存） / fallback（随包数据）
    """
    try:
        limit = int(request.query.get("limit", "20") or 20)
    except (TypeError, ValueError):
        limit = 20
    limit = max(1, min(limit, 50))

    now = time.time()
    cached = _CACHE["articles"]
    if cached and (now - _CACHE["ts"]) < _CACHE_TTL:
        return web.json_response({
            "ok": True, "articles": cached[:limit],
            "source": "cache", "updated": _CACHE["ts"],
        })

    loop = asyncio.get_event_loop()
    live = await loop.run_in_executor(None, _fetch_live, limit)
    if live:
        _CACHE.update({"ts": now, "articles": live, "source": "live"})
        return web.json_response({
            "ok": True, "articles": live[:limit], "source": "live", "updated": now,
        })

    fallback = _load_fallback()
    if fallback:
        # 实时失败也刷新时间戳，避免每次打开画布都重试接口
        _CACHE.update({"ts": now, "articles": fallback, "source": "fallback"})
        return web.json_response({
            "ok": True, "articles": fallback[:limit], "source": "fallback", "updated": now,
            "note": "实时接口暂不可用，展示随包经验文章",
        })
    return web.json_response({
        "ok": False, "articles": [], "source": "none", "updated": now,
        "note": "无可用文章数据",
    }, status=503)


# ---------------- 展示节点（无输入 / 无输出） ----------------

class FxAiExperienceShare:
    VERSION = "1.0"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # 隐藏标记：前端 JS 会藏起来；换卡片配置时用来对齐版本。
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
