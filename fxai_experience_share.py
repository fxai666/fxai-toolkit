# -*- coding: utf-8 -*-
"""凤希AI - 经验分享节点（自包含展示）+ 文章列表本地接口。

和另外两个展示节点的分工：
  - FxAiBrandNotice    ：我们是谁、去哪下（品牌 + 群号 + 下载）
  - FxAiHelpGuide      ：怎么用（教程入口按钮）
  - FxAiExperienceShare：看经验（最新公众号干货文章，卡片 + 分页，点击跳原文）

数据来源：官网公开接口 `weixin/proxy/articlelist`（site=1，后台同步入库的公众号图文，
对所有访客开放，**不需要任何签名 / 登录态 / 凭据**）。后端做 10 分钟缓存，接口不可用时
回退到随包 experience_articles.json。前端只拿到 标题 / 分类 / 链接 / 封面。
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from aiohttp import web

_PKG_DIR = Path(__file__).resolve().parent
_FALLBACK_FILE = _PKG_DIR / "experience_articles.json"
_CACHE_TTL = 600  # 秒：上游有频率考虑，10 分钟内不重复拉
_CACHE = {"ts": 0.0, "articles": None, "source": "cache"}

# 公开文章列表接口：官网 api 主机 + 公开端点，无需凭据（与关于页 about.html 同一接口）
_ARTICLE_API = "https://www.fxai.site/api/store/weixin/proxy/articlelist"

# 分类英文键 → 中文标签（接口 category 字段取值，见 categorycounts）
_CATEGORY_LABEL = {
    "workflow": "工作流",
    "auto": "自动化",
    "deploy": "部署",
    "devlog": "开发日志",
    "thought": "思考",
    "member": "会员",
    "wechat": "公众号",
    "other": "其他",
}


# ---------------- 数据获取（后端专用，前端不可见） ----------------

def _load_fallback():
    """读随包兜底数据；文件缺失/损坏时返回空列表，不抛异常。"""
    try:
        data = json.loads(_FALLBACK_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _fetch_live(limit):
    """调官网公开接口拿最新公众号图文。成功返回 list[dict]，失败返回 None。

    公开端点：GET weixin/proxy/articlelist?site=1&curpage=1&pagesize=N
    - 不需要 configid / appsecret / usertoken / 签名，任何用户都能取
    - 字段：title / cover / url / category（无摘要、无日期，接口本身不提供）
    """
    params = urllib.parse.urlencode({"site": 1, "curpage": 1, "pagesize": int(limit)})
    url = _ARTICLE_API + "?" + params
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fxai-toolkit-experience-share"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        raw = data.get("list") or []
        out = []
        for a in raw:
            cat = str(a.get("category") or "").strip()
            out.append({
                "title": a.get("title") or "",
                "digest": _CATEGORY_LABEL.get(cat, cat),  # 卡片副标题用分类标签
                "category": cat,
                "cover": a.get("cover") or "",
                "url": a.get("url") or "",
                "date": "",
            })
        return [x for x in out if x["title"] and x["url"]] or None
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
