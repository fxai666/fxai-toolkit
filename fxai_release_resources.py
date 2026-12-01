import gc
import os
import sys
import time

import torch
import comfy.model_management


def _rss_gib():
    """当前进程常驻内存（GiB）。读不到返回 None，绝不因为测内存把流程搞挂。"""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1048576.0
    except Exception:
        pass
    try:
        import ctypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / 1073741824.0
    except Exception:
        return None


def _malloc_trim():
    """把 glibc 的空闲堆还给操作系统。

    这是整条链上唯一能真正降低 RSS 的一步：gc.collect() 只把对象标成可回收，
    空闲出来的堆仍在进程里，内核看不到，容器照样按 RSS 记账。分段循环跑久了
    就会一路涨到容器内存上限被 OOM 杀掉（2026-12-01 超分第 8 段就是这么崩的）。

    Windows 没有对应机制，返回 False；不要用 SetProcessWorkingSetSize 顶替，
    那是强制换出到页面文件，下一段读回来能慢 20 倍（见 fxai_video_save 注释）。
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim.restype = ctypes.c_int
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        return bool(libc.malloc_trim(0))
    except Exception:
        return False


def release_resources(unload_models=True, empty_cuda=True, shrink_working_set=True,
                      deep=False):
    """释放显存 / 内存。全包唯一的实现，各个清理节点都调它。

    :param unload_models: 卸载 ComfyUI 里所有已加载的模型
    :param empty_cuda: 清 CUDA 显存池 + IPC 句柄
    :param shrink_working_set: Windows 上把进程工作集还给系统（分段循环里必须关）
    :param deep: 完整清理。多轮 gc + malloc_trim 把空闲堆还给系统，
                 用于「跑 N 段之后的兜底」，见 fxai_video_save 的完整清理间隔。

    :return: {"rss_before", "rss_after", "trimmed"}，取不到就是 None，调用方可忽略。
    """
    rss_before = _rss_gib() if deep else None
    t0 = time.time() if deep else 0.0

    # 1. ComfyUI 缓存清理
    comfy.model_management.soft_empty_cache()

    # 2. 卸载模型
    if unload_models:
        comfy.model_management.unload_all_models()

    # 3. 清空 CUDA 显存
    if empty_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # 4. Python 内存垃圾回收（deep 多跑两轮，先把循环引用清干净再交给 libc）
    gc.collect()
    if deep:
        gc.collect()
        gc.collect()

    # 5. 空闲堆还给系统 —— 必须排在所有释放动作之后，否则刚 trim 完又分配回去
    trimmed = _malloc_trim() if deep else False

    # 6. Windows 虚拟内存释放（deep 时强制跳过，避免下一段从页面文件读回来）
    if shrink_working_set and not deep and os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.GetCurrentProcess()
            kernel32.SetProcessWorkingSetSize(handle, -1, -1)
        except Exception:
            pass

    rss_after = _rss_gib() if deep else None
    return {"rss_before": rss_before, "rss_after": rss_after, "trimmed": trimmed,
            "elapsed": (time.time() - t0) if deep else 0.0}


class FxAiReleaseResources:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "输入": ("*", {}),
            },
            "optional": {
                "卸载所有模型": ("BOOLEAN", {"default": True, "label_on": "是", "label_off": "否"}),
                "清空CUDA显存": ("BOOLEAN", {"default": True, "label_on": "是", "label_off": "否"}),
                "完整清理": ("BOOLEAN", {
                    "default": False,
                    "label_on": "是",
                    "label_off": "否",
                    "tooltip": "额外做多轮 gc + malloc_trim，把空闲堆真正还给系统。\n"
                               "显存清理是快的，这步是治「跑久了内存一路涨」的。",
                }),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "release_all_resources"
    CATEGORY = "凤希AI/工具"
    OUTPUT_NODE = True

    def release_all_resources(self, 输入, 卸载所有模型=True, 清空CUDA显存=True, 完整清理=False):
        try:
            info = release_resources(unload_models=卸载所有模型, empty_cuda=清空CUDA显存,
                                     deep=完整清理)
            if 完整清理 and info and info.get("rss_before") is not None:
                print(f"[凤希AI] ✅ 资源释放完成！常驻 "
                      f"{info['rss_before']:.1f}G → {info['rss_after']:.1f}G")
            else:
                print("[凤希AI] ✅ 资源释放完成！")
        except Exception as e:
            print(f"[凤希AI] 释放出错：{str(e)}")

        return ()
