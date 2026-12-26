# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

"""凤希AI · 异常自愈守卫（显存/内存异常不中断服务）

为什么要这个模块
================
第 2 段开始 "Model Initializing" 时整条服务会被打死，
`/system_stats` 返回 500、队列卡在 running 1，只能重启进程。日志链是：

    torch.AcceleratorError: CUDA error: out of memory      ← pinned_memory._steal_pin
      → sync_all_offload_streams → stream.synchronize()
    RuntimeError: aimdo memory compile error               ← 原生层把它包了一层
    RuntimeError: HostBuffer.truncate failed               ← 卸载链路二次崩

关键在第二步：`aimdo` 把 CUDA OOM 包成了一个普通 `RuntimeError`，
而 ComfyUI 的 `is_oom()` 只认 `OOM_EXCEPTION` 和 `AcceleratorError`：

    def is_oom(e):
        if isinstance(e, OOM_EXCEPTION): return True
        if isinstance(e, ACCELERATOR_ERROR) and (... "out of memory" ...): return True
        return False

于是 `execution.py` 里那段「Got an OOM, unloading all loaded models」根本不会执行 ——
本该卸载模型自愈的路径被跳过了，模型继续占着 32.4G，随后 truncate 再崩一次，
进程就废了。

四层兜底
========
L1  **认得出 OOM**：把 `is_oom()` 包一层，`aimdo memory compile error`、
    `HostBuffer.*`、`CUDA error` 也判成 OOM。这样 ComfyUI 自带的
    「打印内存摘要 + 卸载所有模型」逻辑就会正常触发 —— 错误照常报给前端，
    但进程是干净的，队列能接着跑下一个任务。

L2  **清理链路不二次崩**：`HostBuffer.truncate / unregister / register` 失败
    只记日志、不抛异常。清理失败 ≠ 执行失败，不该中断整条 prompt。

L3  **硬回收 recover()**：清异步 CUDA 错误 → 卸模型 → 清显存池 → 回收 IPC
    → gc → 重置 pinned 记账 → 收缩工作集。可反复调用，幂等。

L4  **接口**：`GET /fxai/guard/status`、`POST /fxai/guard/recover`。
    服务卡住时不用重启进程，打一下 recover 就回来了：

        curl -X POST http://127.0.0.1:8188/fxai/guard/recover

L5  **提交前预检**：挂在 `PromptQueue.put` 上，**只对视频类任务**在队列空时自动清一遍
    再入队（生图/写歌/人声分离一律不清，清了只会白烧重新 stage 的时间）。
    连续排队提交只有第一条会清，队列非空一律跳过 —— 卸模型会把正在跑的任务直接打死。
    脚本可先打 `POST /fxai/guard/preflight` 做严格校验（回收有失败步骤 / 显存余量不足
    就拒绝提交，提示重启）。

环境变量
========
    FXAI_GUARD=0                       关掉全部兜底（排查「是不是守卫搞的」时用）
    FXAI_GUARD_LOG=0                   不打印恢复日志
    FXAI_PREFLIGHT=0                   关掉提交前自动清理
    FXAI_PREFLIGHT_MIN_FREE_GB=2.0     预检要求的最低可用显存（GB）
"""

import gc
import os
import subprocess
import threading
import time
import traceback

_state = {
    "installed": False,
    "recover_count": 0,
    "last_recover_at": None,
    "last_recover_reason": "",
    "last_recover_steps": [],
    "last_error": "",
    "last_error_at": "",
    "last_error_kind": "none",
    "error_log": [],
    "errors_seen": 0,
    "last_preflight_at": 0,
}

# 最近的错误摘要，供提交链判因（HTTP 5xx / OOM 到底是显存还是服务本身）。
_ERROR_LOG = []
# 空载固有开销（CUDA 上下文 + aimdo 虚拟地址保留），仅用于算「残留增量」。
_IDLE_USED_GIB = float(os.environ.get("FXAI_GUARD_IDLE_GIB", "1.2"))
_SKIP_RECOVER_GIB = float(os.environ.get("FXAI_GUARD_SKIP_GIB", "1.0"))

_EXECUTOR = None
_PREFLIGHT_LOCK = threading.Lock()

_ENABLED = os.environ.get("FXAI_GUARD", "1") != "0"
_VERBOSE = os.environ.get("FXAI_GUARD_LOG", "1") != "0"
# 任务跑完自动把模型和缓存放掉。默认开 —— 不放的话跑完一条 32G 模型的活儿，
# 进程会一直占着约 69G 内存（跑完仍占 69G / 显存 6.2G）。
# 代价：下次开跑要重新 stage 一遍权重（约 1-2 分钟）。要连续调参就设 0。
_AUTO_FREE = os.environ.get("FXAI_AUTO_FREE", "1") != "0"
# 提交前自动清理：队列空时先把上一条任务留下的显存/内存/执行缓存清干净再入队。
# 挂在 PromptQueue.put 上，UI 和所有脚本提交都覆盖。关掉：FXAI_PREFLIGHT=0
_PREFLIGHT = os.environ.get("FXAI_PREFLIGHT", "1") != "0"
_MIN_FREE_GB = float(os.environ.get("FXAI_PREFLIGHT_MIN_FREE_GB", "2.0"))

# 这些片段出现在异常里，就按「显存/内存不足」处理
_OOM_HINTS = (
    "aimdo memory compile error",
    "hostbuffer",
    "host buffer",
    "out of memory",
    "cuda error",
    "cuda out of memory",
    "memory allocation",
    "not enough memory",
    "pinned memory",
)


def _log(msg):
    if _VERBOSE:
        print(f"[凤希AI] 守卫：{msg}", flush=True)


def looks_like_oom_text(text):
    """文本级显存错误判据，供状态接口与提交链共用。"""
    return any(h in (text or "").lower() for h in _OOM_HINTS)


def looks_like_oom(ex):
    """字符串级兜底判断：`aimdo` 把 OOM 包成普通 RuntimeError，只能看文本。"""
    if ex is None:
        return False
    return looks_like_oom_text(f"{type(ex).__name__}: {ex}")


def _record_error(text, kind="other"):
    """结构化记录最近错误，让 /fxai/guard/status 能回答「刚才是什么错」。"""
    short = str(text)[:500]
    at = time.strftime("%Y-%m-%d %H:%M:%S")
    kind = "memory" if looks_like_oom_text(short) else kind
    _state["last_error"] = short
    _state["last_error_at"] = at
    _state["last_error_kind"] = kind
    _state["errors_seen"] += 1
    _ERROR_LOG.append({"at": at, "kind": kind, "text": short})
    del _ERROR_LOG[:-8]
    _state["error_log"] = list(_ERROR_LOG)


# ---------------------------------------------------------------- 硬回收

def _reset_pin_accounting():
    """全部模型卸载后，pinned 记账理应归零。

    `truncate` 失败会让 `TOTAL_PINNED_MEMORY` 虚高。虚高之后每一次 pin 都会
    判成「超预算」→ 走 `_steal_pin` 分支 → 每次都撞同一个 CUDA 错误，
    等于把后续所有段都判死刑。所以回收完必须把它抹平。
    """
    import comfy.model_management as mm
    before = getattr(mm, "TOTAL_PINNED_MEMORY", 0)
    mm.TOTAL_PINNED_MEMORY = 0
    return before


def _shrink_working_set():
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.GetCurrentProcess()
        kernel32.SetProcessWorkingSetSize(handle, -1, -1)
    except Exception:
        pass


def recover(reason="手动", quiet=False, shrink=False):
    """硬回收。每一步单独 try，任何一步失败都不影响其余步骤。

    :param shrink: 是否强制收缩进程工作集（SetProcessWorkingSetSize）。
        默认 **False** —— 它会把 staged 的 32.4G 权重换出到页面文件，
        下一段重新 stage 时「模型初始化」从 1 分 15 秒涨到 28 分 51 秒
        。只有手动排查/要立刻把内存还给系统时才开。
    """
    import comfy.model_management as mm
    import torch

    steps = []

    def step(name, fn):
        t0 = time.time()
        try:
            detail = fn()
            steps.append({"step": name, "ok": True,
                          "ms": int((time.time() - t0) * 1000),
                          "detail": detail})
        except Exception as e:
            steps.append({"step": name, "ok": False,
                          "ms": int((time.time() - t0) * 1000),
                          "detail": f"{type(e).__name__}: {e}"})

    step("清异步CUDA错误", mm.discard_cuda_async_error)
    step("卸载所有模型", mm.unload_all_models)
    step("清软缓存", mm.soft_empty_cache)
    step("CUDA同步", lambda: torch.cuda.synchronize() if torch.cuda.is_available() else "无CUDA")
    step("清显存池", lambda: torch.cuda.empty_cache() if torch.cuda.is_available() else "无CUDA")
    step("回收IPC句柄", lambda: torch.cuda.ipc_collect() if torch.cuda.is_available() else "无CUDA")
    step("垃圾回收", lambda: (gc.collect(), gc.collect())[1])
    step("重置pinned记账", _reset_pin_accounting)
    if shrink:
        step("收缩工作集", _shrink_working_set)
    # 最后再清一次：卸载过程本身可能又塞进新的异步错误
    step("收尾清异步错误", mm.discard_cuda_async_error)

    _state["recover_count"] += 1
    _state["last_recover_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _state["last_recover_reason"] = reason
    _state["last_recover_steps"] = steps

    bad = [s for s in steps if not s["ok"]]
    if not quiet:
        _log(f"硬回收完成（{reason}）第 {_state['recover_count']} 次"
             + (f"，{len(bad)} 步失败：{[s['step'] for s in bad]}" if bad else "，全部成功"))
    else:
        print(f"[凤希AI] 守卫：已释放显存与内存（{reason}）"
              + (f"，{len(bad)} 步失败" if bad else ""), flush=True)
    return {"ok": not bad, "reason": reason, "steps": steps}


# ---------------------------------------------------------------- 补丁

def _patch_is_oom():
    """让 ComfyUI 的 is_oom() 认得出 aimdo 包装过的 OOM。"""
    import comfy.model_management as mm
    orig = mm.is_oom
    if getattr(orig, "_fxai_guarded", False):
        return False

    def is_oom(e):
        if orig(e):
            return True
        if looks_like_oom(e):
            # 顺手把残留的异步 CUDA 错误清掉，否则下一次同步还会炸
            try:
                mm.discard_cuda_async_error()
            except Exception:
                pass
            _record_error(f"{type(e).__name__}: {e}", "memory")
            return True
        return False

    is_oom._fxai_guarded = True
    mm.is_oom = is_oom
    return True


def _patch_host_buffer():
    """HostBuffer 的清理类方法失败只记日志，不抛。

    只包 truncate / unregister / register —— `extend` 有返回值（偏移量），
    包了会把「返回 False」当成偏移 0，反而更糟。
    """
    try:
        import comfy_aimdo.host_buffer as hb
    except Exception as e:
        _log(f"没找到 comfy_aimdo.host_buffer，跳过 L2：{e}")
        return False

    cls = getattr(hb, "HostBuffer", None)
    if cls is None:
        return False

    patched = False
    for name in ("truncate", "unregister", "register"):
        orig = getattr(cls, name, None)
        if orig is None or getattr(orig, "_fxai_guarded", False):
            continue

        def make(name, orig):
            def wrapper(self, *args, **kwargs):
                try:
                    return orig(self, *args, **kwargs)
                except RuntimeError as e:
                    _record_error(f"HostBuffer.{name}: {e}", "memory")
                    _log(f"HostBuffer.{name} 失败，已忽略（清理失败不影响执行）：{e}")
                    return None
            wrapper._fxai_guarded = True
            wrapper.__name__ = name
            wrapper.__doc__ = orig.__doc__
            return wrapper

        setattr(cls, name, make(name, orig))
        patched = True

    return patched


def _patch_unload():
    """unload_all_models 自己也可能抛（detach → truncate），包一层。"""
    import comfy.model_management as mm
    orig = mm.unload_all_models
    if getattr(orig, "_fxai_guarded", False):
        return False

    def unload_all_models(*a, **kw):
        try:
            return orig(*a, **kw)
        except Exception as e:
            _record_error(f"unload_all_models: {type(e).__name__}: {e}", "memory")
            _log(f"卸载模型时报错，已忽略：{type(e).__name__}: {e}")
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
            return None

    unload_all_models._fxai_guarded = True
    mm.unload_all_models = unload_all_models
    return True


def _patch_debug_summary():
    """OOM 分支里会调 debug_memory_summary() → torch.cuda.memory_summary()。

    显存炸完那一刻这个调用本身就可能抛（上下文已脏），一抛就把整段
    「Got an OOM, unloading all loaded models」的自愈逻辑带走了 ——
    所以它必须永不失败。
    """
    import comfy.model_management as mm
    orig = getattr(mm, "debug_memory_summary", None)
    if orig is None or getattr(orig, "_fxai_guarded", False):
        return False

    def debug_memory_summary(*a, **kw):
        try:
            return orig(*a, **kw)
        except Exception as e:
            return f"（内存摘要取不到：{type(e).__name__}: {e}）"

    debug_memory_summary._fxai_guarded = True
    mm.debug_memory_summary = debug_memory_summary
    return True


def _patch_auto_free():
    """整条任务跑完（成功或失败）自动释放模型与显存/内存，并记下 executor。

    ComfyUI 默认「跑完不卸载」，为的是下次跑得快。代价是跑完一条 32G 模型的活儿，
    进程会一直占着 69G 内存不放。手动 `POST /free`
    能放掉（69.17G → 5.95G），这里把它做成自动的。

    提交前预检要拿这个 executor 清执行缓存，所以即使 FXAI_AUTO_FREE=0
    也要装这层包装，只是跳过 finally 里的回收。
    """
    try:
        import execution
    except Exception:
        return False

    cls = getattr(execution, "PromptExecutor", None)
    if cls is None:
        return False
    orig = cls.execute
    if getattr(orig, "_fxai_guarded", False):
        return False

    def execute(self, *args, **kwargs):
        global _EXECUTOR
        _EXECUTOR = self
        if not _AUTO_FREE:
            return orig(self, *args, **kwargs)
        try:
            return orig(self, *args, **kwargs)
        finally:
            try:
                recover(reason="任务结束", quiet=True)
            except Exception as e:
                _log(f"任务结束释放失败：{type(e).__name__}: {e}")

    execute._fxai_guarded = True
    cls.execute = execute
    if not _AUTO_FREE:
        _log("FXAI_AUTO_FREE=0：只记录执行器，任务结束不自动回收")
    return True


def _patch_error_handler():
    """prompt 失败时先让 ComfyUI 把错误报给前端，再硬回收。

    放在 handle_execution_error 而不是 execute：前者每个失败 prompt 恰好调一次，
    而且已经拿到了 error 字典，不侵入执行循环。
    """
    try:
        import execution
    except Exception as e:
        _log(f"导入 execution 失败，跳过 L3：{e}")
        return False

    cls = getattr(execution, "PromptExecutor", None)
    if cls is None:
        return False

    orig = cls.handle_execution_error
    if getattr(orig, "_fxai_guarded", False):
        return False

    def handle_execution_error(self, prompt_id, prompt, current_outputs, executed, error, ex):
        try:
            orig(self, prompt_id, prompt, current_outputs, executed, error, ex)
        except Exception as e:
            _log(f"上报错误本身失败：{type(e).__name__}: {e}")
        finally:
            try:
                _record_error(f"{type(ex).__name__}: {ex}",
                              "memory" if looks_like_oom(ex) else "other")
            except Exception:
                pass
            if looks_like_oom(ex):
                try:
                    recover(reason=f"prompt {str(prompt_id)[:8]} 显存/内存异常")
                except Exception as e:
                    _log(f"回收失败：{type(e).__name__}: {e}")

    handle_execution_error._fxai_guarded = True
    cls.handle_execution_error = handle_execution_error
    return True


# ---------------------------------------------------------------- 状态

def _hardware_status():
    """物理卡硬件实况，供接口回答「现在显存硬件是什么情况」。"""
    try:
        txt = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
        rows = []
        for line in txt.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 5 and p[0].isdigit() and p[2].isdigit():
                rows.append({"index": int(p[0]), "name": p[1],
                             "used_gib": round(int(p[2]) / 1024.0, 2),
                             "total_gib": round(int(p[3]) / 1024.0, 2),
                             "util_pct": p[4]})
        return rows
    except Exception as e:
        return [{"error": f"{type(e).__name__}: {e}"}]


def status():
    import comfy.model_management as mm
    out = dict(_state)
    out["enabled"] = _ENABLED
    out["hardware"] = _hardware_status()
    out["idle_used_gib"] = _IDLE_USED_GIB
    out["skip_recover_gib"] = _SKIP_RECOVER_GIB
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            used = (total - free) / 2**30
            out["vram"] = {"free_gb": round(free / 2**30, 2),
                           "total_gb": round(total / 2**30, 2),
                           "used_gb": round(used, 2),
                           "device": torch.cuda.current_device()}
            out["residual_gib"] = round(max(0.0, used - _IDLE_USED_GIB), 2)
    except Exception as e:
        out["vram"] = {"error": f"{type(e).__name__}: {e}"}
        out["residual_gib"] = None
    try:
        out["pinned_gb"] = round(getattr(mm, "TOTAL_PINNED_MEMORY", 0) / 2**30, 2)
        out["pinned_budget_gb"] = round(getattr(mm, "MAX_PINNED_MEMORY", 0) / 2**30, 2)
        out["models_loaded"] = len(getattr(mm, "current_loaded_models", []) or [])
    except Exception:
        pass
    out["error_log"] = list(_ERROR_LOG)
    return out


# ------------------------------------------------------------ 提交前预检

def _queue():
    try:
        from server import PromptServer
        return getattr(getattr(PromptServer, "instance", None), "prompt_queue", None)
    except Exception:
        return None


def preflight(reason="提交前", min_free_gb=None, q=None):
    """提交前把上一条任务留下的东西清干净，并判断这个进程还能不能接活。

    队列非空时一律跳过：这时候卸模型会把正在跑的任务直接打死。
    拿不到队列也拒绝 —— 确认不了安全就不清。
    """
    if q is None:
        q = _queue()
    if q is None:
        return {"ok": False, "skipped": False,
                "message": "拿不到任务队列，无法确认安全，拒绝提交"}

    remaining = q.get_tasks_remaining()
    if remaining != 0:
        return {"ok": True, "skipped": True, "remaining": remaining,
                "message": f"队列里还有 {remaining} 个任务，跳过清理（不能卸正在跑的模型）"}

    if min_free_gb is None:
        min_free_gb = _MIN_FREE_GB

    steps = []
    if _EXECUTOR is None:
        steps.append({"step": "清执行缓存", "ok": True, "detail": "执行器未就绪，跳过"})
    else:
        try:
            _EXECUTOR.reset()
            steps.append({"step": "清执行缓存", "ok": True, "detail": "已重建 CacheSet"})
        except Exception as e:
            steps.append({"step": "清执行缓存", "ok": False,
                          "detail": f"{type(e).__name__}: {e}"})

    # 释放前先探测：残留低于阈值、显存余量够、pinned 归零时跳过硬回收。
    # 提交公共层的门禁已按同一判据清过一遍，此处再做一次 recover 属重复卸载。
    st0 = status()
    free0 = st0.get("vram", {}).get("free_gb")
    residual0 = st0.get("residual_gib")
    pinned0 = st0.get("pinned_gb")
    already_clean = (
        isinstance(free0, (int, float)) and free0 >= min_free_gb
        and isinstance(residual0, (int, float)) and residual0 <= _SKIP_RECOVER_GIB
        and isinstance(pinned0, (int, float)) and pinned0 <= 0.01
    )
    if already_clean:
        steps.append({"step": "硬回收", "ok": True,
                      "detail": f"释放前探测残留 {residual0:.2f}G ≤ {_SKIP_RECOVER_GIB:.2f}G，跳过"})
        st = st0
    else:
        rec = recover(reason=reason, quiet=True, shrink=False)
        steps.extend(rec["steps"])
        st = status()

    free = st.get("vram", {}).get("free_gb")
    failed = [s["step"] for s in steps if not s["ok"]]
    vram_unknown = not isinstance(free, (int, float))
    low_vram = (not vram_unknown) and free < min_free_gb
    ok = not failed and not low_vram and not vram_unknown

    out = {
        "ok": ok,
        "skipped": False,
        "recovered": not already_clean,
        "residual_gib": residual0,
        "models_loaded": st0.get("models_loaded"),
        "need_restart": bool(failed),
        "low_vram": low_vram,
        "vram_free_gb": free,
        "min_free_gb": min_free_gb,
        "pinned_gb": st.get("pinned_gb"),
        "failed_steps": failed,
        "steps": steps,
    }
    if ok:
        _state["last_preflight_at"] = time.time()
        out["message"] = (f"释放前探测已干净（残留 {residual0:.2f}G），跳过回收，显存可用 {free:.2f}G"
                          if already_clean else f"提交前清理完成，显存可用 {free:.2f}G")
    else:
        if failed:
            out["message"] = "硬回收有失败步骤，CUDA 上下文可能已脏，请重启 ComfyUI 再提交"
        elif vram_unknown:
            out["message"] = "读不到显存余量，无法确认安全，请重启 ComfyUI 再提交"
        else:
            out["message"] = (f"显存只剩 {free:.2f}G（要求 ≥ {min_free_gb:.1f}G），"
                              "请检查占用或重启 ComfyUI")
        _log("提交前预检未通过：" + out["message"])
    return out


_VIDEO_CLASS_HINTS = (
    # 视频类工作流独有节点（图片/写歌/人声分离都不含）——用于在没有 kind 标记时判类
    "FxAiMiniMaxImageToVideo", "FxAiMiniMaxVideoSaveV2", "FxAiVideoManager",
    "LTXVConcatAVLatent", "RelayVSRConditioning", "VSRDecode",
)
_VIDEO_KINDS = {
    "mv", "mv_seg", "mv_multiref", "mv_single", "mv_scese", "mv_scene",
    "h3_swap", "h3swap", "short_drama", "drama", "digital_human", "dh",
    "relay_vsr", "upscale", "video", "ad_video", "slide_video",
}


def _is_video_item(item):
    """这条提交是不是「视频类任务」。

    🔴 用户口径（2026-12-12 重申）：**生图提交前不许清显存/内存**，只有视频任务
    第一次提交才清。以前这里无条件清，导致每张场景图提交时都 unload_all_models，
    下一张又要重新 stage 权重（白烧几分钟）。

    入队形态：`PromptQueue.put((number, prompt_id, prompt, extra_data, outputs, sensitive))`
    ——是**元组**不是字典，早期按字典读会抛异常并误判成视频（实测 03:09 又清了一次）。
    判类顺序：① `extra_data.fxai_kind`；② 图里有没有视频独有节点；③ 判不出来就**不清**
    （视频侧还有客户端 `gpu_gate` 兜底，宁可少清不可误清）。
    """
    try:
        if isinstance(item, (tuple, list)):
            prompt = item[2] if len(item) > 2 else {}
            extra = item[3] if len(item) > 3 else {}
        elif isinstance(item, dict):
            prompt = item.get("prompt") or {}
            extra = item.get("extra_data") or {}
        else:
            return False
        kind = str((extra or {}).get("fxai_kind") or "").strip().lower()
        if kind:
            return kind in _VIDEO_KINDS
        for node in (prompt or {}).values():
            if not isinstance(node, dict):
                continue
            ct = str(node.get("class_type") or "")
            if any(h in ct for h in _VIDEO_CLASS_HINTS):
                return True
    except Exception:
        return False
    return False


def _patch_queue_put():
    """所有 /prompt 提交的必经之路：**视频类任务**队列空时自动做一次提交前清理。

    全局锁把「查队列 → 清理 → 入队」串行化。连续提交时第一条持锁清完并入队，
    后几条进来时 get_tasks_remaining() 已经 > 0，直接入队，
    绝不会在任务跑着的时候卸模型。

    ⚠️ 生图/写歌/人声分离等非视频任务**一律不清**（`_is_video_item`）：清一次要重新
    stage 十几 G 权重，图片任务被清一次就白烧 1-2 分钟，且完全没有收益。
    """
    if not _PREFLIGHT:
        return False
    try:
        import execution
    except Exception:
        return False
    cls = getattr(execution, "PromptQueue", None)
    if cls is None:
        return False
    orig = cls.put
    if getattr(orig, "_fxai_guarded", False):
        return False

    def put(self, item):
        with _PREFLIGHT_LOCK:
            try:
                if (self.get_tasks_remaining() == 0
                        and time.time() - _state["last_preflight_at"] > 30
                        and _is_video_item(item)):
                    preflight(reason="提交前(自动)", q=self)
            except Exception as e:
                _log(f"提交前自动清理失败（不影响提交）：{type(e).__name__}: {e}")
            return orig(self, item)

    put._fxai_guarded = True
    cls.put = put
    return True


# ---------------------------------------------------------------- 路由

async def guard_status(request):
    from aiohttp import web
    return web.json_response(status())


async def guard_preflight(request):
    from aiohttp import web
    try:
        data = await request.json()
    except Exception:
        data = {}
    return web.json_response(preflight(reason=data.get("reason") or "提交前"))


async def guard_recover(request):
    from aiohttp import web
    reason = "接口调用"
    # 默认不收缩工作集：SetProcessWorkingSetSize 会把 staged 权重换出到页面文件，
    # 下一段「模型初始化」从 1:15 涨到 28:51。
    # 整批任务跑完、确实要把内存还给系统时才显式传 {"shrink": true}。
    shrink = False
    try:
        data = await request.json()
        reason = data.get("reason") or reason
        if "shrink" in data:
            shrink = bool(data["shrink"])
    except Exception:
        pass
    return web.json_response(recover(reason=reason, shrink=shrink))


def _register_routes():
    try:
        from server import PromptServer
        routes = getattr(getattr(PromptServer, "instance", None), "routes", None)
        if routes is None:
            return False
        routes.get("/fxai/guard/status")(guard_status)
        routes.post("/fxai/guard/recover")(guard_recover)
        routes.post("/fxai/guard/preflight")(guard_preflight)
        routes.get("/fxai/guard/preflight")(guard_preflight)
        return True
    except Exception as e:
        _log(f"注册路由失败：{e}")
        return False


# ---------------------------------------------------------------- 安装

def install():
    if not _ENABLED:
        print("[凤希AI] 守卫：FXAI_GUARD=0，已关闭", flush=True)
        return False
    if _state["installed"]:
        return True

    done = {
        "is_oom": _patch_is_oom(),
        "host_buffer": _patch_host_buffer(),
        "unload": _patch_unload(),
        "debug_summary": _patch_debug_summary(),
        "error_handler": _patch_error_handler(),
        "auto_free": _patch_auto_free(),
        "routes": _register_routes(),
        "preflight_put": _patch_queue_put(),
    }
    _state["installed"] = True
    _log("已安装 " + " / ".join(k for k, v in done.items() if v)
         + ("  |  跳过 " + " / ".join(k for k, v in done.items() if not v)
            if not all(done.values()) else ""))
    return True


if __name__ == "__main__":
    # 命令行直接回收：python fxai_guard.py 127.0.0.1:8188
    import json
    import sys
    import urllib.request

    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8188"
    url = f"http://{host}/fxai/guard/recover"
    body = json.dumps({"reason": "命令行"}).encode("utf-8")
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            print(json.dumps(json.loads(r.read().decode()), ensure_ascii=False, indent=1))
    except Exception as e:
        print(f"调用失败：{type(e).__name__}: {e}")
        traceback.print_exc()
