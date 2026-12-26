import gc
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
    就会一路涨到容器内存上限被 OOM 杀掉（超分第 8 段就是这么崩的）。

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


_OUTPUTS_CACHE = None


_OUTPUTS_LOOKED = False


def _comfy_outputs_cache():
    """拿到 ComfyUI 执行器的节点输出缓存。

    真实结构（ComfyUI execution.py）：
        693:  self.caches = CacheSet(...)        ← PromptExecutor 上的属性叫 caches
        149:  self.outputs = RAMPressureCache()  ← 缓存本体在 CacheSet 里
    所以路径是 executor.caches.outputs，**不是** executor.outputs。
    写成 getattr(obj, "outputs") 会拿到 None（PromptExecutor 上没这个属性），
    强制清缓存形同没写（日志「清缓存 0.0G」就是这个原因）。

    官方没暴露引用（main.py 里只是个局部变量 e），只能从 gc 里捞一次并记住。
    捞不到不算错（ComfyUI 改内部结构时会这样），返回 None，清理退化成 gc +
    malloc_trim，不会把流程搞挂；但会打一行提示，免得又静默失效。
    """
    global _OUTPUTS_CACHE, _OUTPUTS_LOOKED
    if _OUTPUTS_CACHE is not None:
        return _OUTPUTS_CACHE
    if _OUTPUTS_LOOKED:
        return None
    _OUTPUTS_LOOKED = True
    try:
        import gc as _gc
        for obj in _gc.get_objects():
            if type(obj).__name__ != "PromptExecutor":
                continue
            # 优先 executor.caches.outputs；没有 caches 时用 executor.outputs
            holder = getattr(obj, "caches", None)
            cand = getattr(holder, "outputs", None) if holder is not None \
                else getattr(obj, "outputs", None)
            if cand is not None and hasattr(cand, "ram_release"):
                _OUTPUTS_CACHE = cand
                print(f"[凤希AI] 已接上 ComfyUI 执行缓存（{type(cand).__name__}），"
                      f"完整清理可以直接淘汰当前 prompt 的输出")
                return cand
        print("[凤希AI] 未找到 ComfyUI 执行缓存，完整清理退化为 gc + malloc_trim")
    except Exception as e:
        print(f"[凤希AI] 查找执行缓存出错：{type(e).__name__}: {e}")
    return None


def _avail_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _free_comfy_cache(free_gib=40.0):
    """踢掉 ComfyUI 执行缓存里「当前这一轮 prompt」的节点输出。

    为什么必须手动踢 —— RAMPressureCache.ram_release() 第一道筛选就是：
        if not free_active and self.used_generation[key] == self.generation:
            continue
    当前这一轮 prompt 用过的缓存永远不淘汰。分段循环 10 段跑在**同一个 prompt**
    里（日志里 "Prompt executed in" 只在最后出现一次），于是每段的源帧（1.3G）
    和超分输出帧（5.2G）就这么一段一段攒着，56G 一到就被内核 OOM 整容器杀掉。
    连崩两次，都停在第 8 段、日志无 traceback。

    注：--cache-none 救不了这个场景，它只在 prompt 结束时清缓存；而我们是
    prompt 内部循环，等不到那个时机。只有 free_active=True 能突破那层保护。

    :return: 实际释放的 GiB（拿不到缓存就返回 0）
    """
    target = _avail_bytes() + int(free_gib * 1073741824)
    try:
        from comfy import memory_management
        freed = memory_management.extra_ram_release(target, free_active=True)
        if freed:
            return (freed or 0) / 1073741824.0
    except Exception:
        pass
    cache = _comfy_outputs_cache()
    if cache is None:
        return 0.0
    try:
        freed = cache.ram_release(target, free_active=True)
        return (freed or 0) / 1073741824.0
    except Exception:
        return 0.0


def _free_pins():
    """释放 ComfyUI 的 pinned（锁页）主机内存——**属于模型侧**，只在卸载模型时做。

    什么时候调：仅在 ``unload_models=True`` 时（末尾「释放资源」节点统一卸模型的
    那一步）。视频保存节点的段间清理（deep=True、unload_models=False）**绝不调**：
    pinned 是模型权重的锁页副本，段间清掉会让下一段重新从磁盘读权重，无限循环
    场景模型必须跨段常驻。

    为什么不做阈值判断（原来的「可用内存离 40G 还差多少」写法已删）：
    绝对 GiB 门槛在 16G/32G 机器上永远凑不满、64G+ 机器上又会跳过；既然这一步
    本来就在卸模型，就一律把剩余的非活动 pin 清干净，不跟总内存挂钩。

    :return: 实际释放的 GiB（拿不到就返回 0）
    """
    try:
        freed = comfy.model_management.free_pins(1e30)
        return (freed or 0) / 1073741824.0
    except Exception:
        return 0.0


def release_resources(unload_models=True, empty_cuda=True, deep=False):
    """释放显存 / 内存。全包唯一的实现，各个清理节点都调它。

    真正治「跑久了内存一路涨」的只有三步，顺序不能换：
        踢执行缓存  →  gc 回收  →  malloc_trim 还堆
    只踢不回收，对象还在堆里、RSS 照涨；只回收不还堆，glibc 攥着不放，内核照样按
    RSS 记账。三步都做完常驻才会降下来；少做一步，内存还挂在进程上。

    其余两步是显存管理，跟内存那条链无关：卸模型（放权重）、清显存池。

    :param unload_models: 卸掉已加载的模型，把权重显存也放出来
                         （MiniMax 走 False，权重跨段常驻不重载）
    :param empty_cuda: 清 CUDA 显存池 + IPC 句柄
    :param deep: 走上面那条内存三步链。三个保存节点每次存完都会走（无条件）。
    :return: {"rss_before", "rss_after", "trimmed", "cache_freed", "elapsed"}
    """
    rss_before = _rss_gib() if deep else None
    t0 = time.time() if deep else 0.0

    # —— 显存侧：模型只在合并后的全局节点卸；段间只清显存池，不动权重 ——
    if unload_models:
        comfy.model_management.unload_all_models()
    if empty_cuda and torch.cuda.is_available():
        comfy.model_management.soft_empty_cache()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    # —— 内存侧三步，顺序不能换 ——
    cache_freed = _free_comfy_cache() if deep else 0.0    # 1. 断引用
    # 段间（unload_models=False）只清缓存张量，绝不碰模型 pin；pin 归模型侧，卸载时一起清
    pins_freed = _free_pins() if unload_models else 0.0
    gc.collect()                                          # 2. 回收对象
    if deep:
        gc.collect()
    trimmed = _malloc_trim() if deep else False            # 3. 还堆给内核

    rss_after = _rss_gib() if deep else None
    return {"rss_before": rss_before, "rss_after": rss_after, "trimmed": trimmed,
            "cache_freed": cache_freed, "pins_freed": pins_freed,
            "elapsed": (time.time() - t0) if deep else 0.0}


def release_after_save(index=-1):
    """保存节点存完之后的统一清理。三个视频保存节点共用这一份，别各写各的。

    🔴 **无条件执行**：只要保存节点跑完就立刻做完整清理，没有开关、没有判断。
    清理是代码自带行为，不对外暴露控件。

    为什么必须清：ComfyUI 的执行缓存会把每段的节点输出原样留着（超分后 5.2G +
    源帧 1.3G = 6.5G/段），而 RAMPressureCache 有条铁律 ——
        if not free_active and self.used_generation[key] == self.generation: continue
    同一轮 prompt 用过的缓存永不淘汰。分段循环 10 段全在一个 prompt 里
    （"Prompt executed in" 只在最后出现一次），于是缓存一路攒到撞穿容器内存上限，
    被内核 OOM 整容器杀掉（都停在第 8 段附近、无 traceback）。
    每段清一次的开销很小，常驻内存不会随段数累积。

    缓存对这种循环没有任何收益：每段帧区间不同，上游必然重算，命中率 0，留着只占内存。

    段间只清「帧张量缓存 + 显存池」，**绝不卸模型**。模型权重跨段复用，
    整个流程跑完、合并出片之后才由末尾的「凤希AI 释放资源」节点统一卸载。

    :param index: 当前段索引，就是节点里现成的「视频序号」；只用于日志，不影响是否清理
    :return: (是否做了清理, 是否属于完整清理) —— 正常路径恒为 (True, True)
    """
    段号 = index + 1 if index >= 0 else None
    label = f"第 {段号} 段" if 段号 else "本次"
    try:
        # unload_models 恒为 False：分段循环里不碰模型权重，这是硬规矩。
        # empty_cuda 恒为 True：显存池里的碎片不是模型，清掉没有损失。
        info = release_resources(unload_models=False, empty_cuda=True, deep=True)
        before = info.get("rss_before")
        if before is not None:
            after = float(info.get("rss_after") or 0.0)
            freed = float(info.get("cache_freed") or 0.0)
            # 常驻内存的降幅才是「真正还给系统」的量；清掉的缓存大部分只是腾空在
            # 进程内部给下一段复用，两个数字不能相加，别加在一起报。
            back = max(0.0, before - after)
            detail = (f"踢掉 {freed:.1f}G 旧帧（腾空给下一段复用）；" if freed > 0
                      else "没找到执行缓存，只做了内存回收；")
            print(f"[凤希AI] {label}已保存｜清理缓存：{detail}"
                  f"进程内存 {before:.1f}G → {after:.1f}G，"
                  f"实际还给系统 {back:.1f}G，耗时 {info.get('elapsed', 0):.1f}s")
            if not info.get("trimmed"):
                print("[凤希AI]   · 本次未能把空闲内存还给系统，下一段可能继续涨")
        else:
            print(f"[凤希AI] {label}已保存｜清理缓存完成")
        return True, True
    except Exception as e:
        print(f"[凤希AI] 自动清理缓存失败（不影响成片）：{type(e).__name__}: {e}")
        return False, True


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


# ---------------------------------------------------------------------------
# 清理透传节点（从 fxai_loop.py 按职责拆出）
# ---------------------------------------------------------------------------
ANY = "*"

class _CleanPassThrough:
    """清理节点的共用骨架：拿一个值、清一遍、原样透传。子类只实现 clean()。

    anything 不是拿来用的，是用来定执行顺序的 —— 接了上一环的输出，
    这个节点才会等上游跑完再清。
    """

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("output",)
    FUNCTION = "clean"
    CATEGORY = "凤希AI/清理"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anything": (ANY, {"tooltip": "接上一环的输出，本节点只负责清理，不动数据。"}),
            },
        }

    def clean(self, anything):
        raise NotImplementedError


class FxAiCleanGpu(_CleanPassThrough):
    """清显存：卸载所有模型 + 清 ComfyUI 的显存缓存，值原样透传。"""

    def clean(self, anything):
        release_resources(unload_models=True, empty_cuda=True)
        return (anything,)


class FxAiClearCache(_CleanPassThrough):
    """清缓存：只做一次垃圾回收，值原样透传。

    不碰 ComfyUI 的执行缓存，也不卸模型 —— 前者会让下游整条重跑（不是省内存，
    是白干一遍），后者会把下一轮要用的权重重新搬回显存。
    """

    def clean(self, anything):
        gc.collect()
        return (anything,)
