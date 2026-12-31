# Copyright (c) 2026 凤希AI/www.fxai.site
# Licensed under MIT License
# 商用需购买商业授权

import subprocess
import sys
import importlib
import os
from aiohttp import web
from server import PromptServer

# ==============================================
# 【顺序要求】把当前目录加入搜索路径
# 必须放在所有 `from . import xxx` 之前：被导入的模块内部用 `import fxai_xxx`
# 这种绝对方式引用同目录模块（如 fxai_sort_utils），路径晚一步插入就已经
# ImportError，整个节点包会加载失败。
# ==============================================
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Windows 下抑制 asyncio Proactor 远程连接断开的噪音日志
if sys.platform == "win32":
    import asyncio.proactor_events
    _orig = asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost
    def _patched(self, exc):
        try:
            _orig(self, exc)
        except ConnectionResetError:
            pass
    asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost = _patched

from . import fxai_api_utils
from . import fxai_node_update
from . import fxai_character_profile_manager
from . import fxai_assets_ui
from . import fxai_video_picker_api

# 无节点，仅 import 时注册自定义采样调度器
from . import fxai_schedulers

def install_package(package):
    try:
        importlib.import_module(package)
        return True
    except ImportError:
        print(f"[凤希AI] 音频分段器：未找到 {package}，正在自动安装...")
        python_exe = sys.executable
        try:
            subprocess.check_call([python_exe, "-m", "pip", "install", package])
            print(f"[凤希AI] 音频分段器：{package} 安装成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"[凤希AI] 音频分段器：安装 {package} 失败: {e}")
            return False

required_packages = ["soundfile","psutil"]
for pkg in required_packages:
    install_package(pkg)

# ==============================================
# 【节点注册配置区】
# 格式：(节点类名, 模块文件名, 界面显示名称)
# ==============================================
NODE_REGISTRY = [
    # 音频类
    ("FxAiAudioSegmenter",        "fxai_audio_segments",        "凤希AI - 音频分段器"),
    ("FxAiAudioSegmenterV2",      "fxai_audio_segments_v2",     "凤希AI - 音频分段器V2"),
    ("FxAiAudioSelector",         "fxai_audio_selector",        "凤希AI - 音频选择器"),
    ("FxAiMelRoformerLoader",     "fxai_melroformer",           "凤希AI - 人声分离模型加载"),
    ("FxAiMelRoformerSampler",    "fxai_melroformer",           "凤希AI - 人声分离"),
    ("FxAIAudioSegmentLoad",      "fxai_audio_frame_load",      "凤希AI - 音频与帧数获取器"),
    ("FxAiMultiAudioLoad",        "fxai_multi_audio_load",      "凤希AI - 多音频加载"),
    ("FxAiAudioManager",          "fxai_audio_manager",         "凤希AI - 音频管理器"),
    ("FxAiLoadAudioByIndex",      "fxai_audio_load",            "凤希AI - 音频管理器 - 音频加载"),
    ("FxAiSingleAudioProc",       "fxai_single_audio_proc",     "凤希AI - 单音频处理器"),
    ("FxAiAudioMerge",            "fxai_audio_merge",           "凤希AI - 多音频合并"),
    ("FxAiAudioAvgSplit",         "fxai_audio_avg_split",       "凤希AI - 音频平均分段器"),
    ("FxAIAudioFrameCalculate",   "fxai_audio_frame_calculate", "凤希AI - 音频帧数计算器"),
    ("FxAiAudioDurationSeg",      "fxai_audio_duration_seg",    "凤希AI - 多音频分片"),
    ("FxAiAudioDurationGetSeg",   "fxai_audio_duration_getseg", "凤希AI - 多音频分片获取"),
    ("FxAiAudioListPreview",      "fxai_audio_list_preview",    "凤希AI - 音频列表预览"),
    ("FxAiMiniMaxFrameCalculate","fxai_minimax_frame_calculate",   "凤希AI - MiniMax帧数计算器"),
    ("FxAiMiniMaxAudioSegmentLoad","fxai_minimax_audio_segment_load","凤希AI - MiniMax音频分段加载"),

    # 场景/文本类
    ("FxAiMultiLineText",         "fxai_multiline_text",        "凤希AI - 场景生成器 - 进Q群与更多的群友学习：775649071"),
    ("FxAiMultiLineTextLoad",     "fxai_multiline_text_load",   "凤希AI - 场景提示词加载器"),
    ("FxAiMultiLineTextGrid",     "fxai_multiline_text_grid",   "凤希AI - 场景多宫格加载器"),
    ("FxaiStoryBoard",            "fxai_story_board",           "凤希AI - 分镜生成器 - 进Q群与更多的群友学习：775649071"),
    ("FxaiStoryBoardV2",          "fxai_story_board",           "凤希AI - 分镜生成器V2 - 进Q群与更多的群友学习：775649071"),
    ("FxaiStoryBoardLoad",        "fxai_story_board_load",      "凤希AI - 分镜数据解析器"),
    ("FxaiStoryBoardLoadV2",      "fxai_story_board_load_v2",   "凤希AI - 分镜数据解析V2"),
    ("FxAiSceneManager",          "fxai_scene_manager",         "凤希AI - 视频场景管理 - 进Q群与更多的群友学习：775649071"),
    ("FxAiSceneManagerV2",        "fxai_scene_manager_v2",      "凤希AI - 视频场景管理V2 - 进Q群与更多的群友学习：775649071"),
    ("FxAiSceneLoad",             "fxai_scene_load",            "凤希AI - 场景数据加载器"),
    ("FxAiSceneLoadV2",           "fxai_scene_load_v2",         "凤希AI - 场景数据加载器V2"),

    # 图像类
    ("FxAiImageManager",          "fxai_image_manager",         "凤希AI - 图像管理器 - 群友扫地僧友情参与开发"),
    ("FxAiImageManagerV2",        "fxai_image_manager_v2",      "凤希AI - 图像管理器V2"),
    ("FxAiImageSaveV1",           "fxai_image_save",            "凤希AI - 图片保存V1（循环保存）"),
    ("FxAiImageDirSelector",      "fxai_image_dir_selector",    "凤希AI - 图片目录选择"),
    ("FxAiLoadImageByIndex",      "fxai_image_load",            "凤希AI - 图像管理器 - 图片加载"),
    ("FxAiImageBatchLoad",        "fxai_image_batch_load",      "凤希AI - 图像管理器 - 批量获取"),
    ("FxAiImageGetSingle",        "fxai_image_get_single",      "凤希AI - 图像管理器 - 获取批量单图"),
    ("FxAiImageDownscale",        "fxai_resize_image_downscale","凤希AI - 图片缩小 - 按倍数"),
    ("FxAiImageBatchConcat",      "fxai_image_batch_concat",    "凤希AI - 图片列表合并"),
    ("FxAiColorMatchSeamlessJoin","fxai_color_match_join",      "凤希AI - 色彩匹配无缝拼接"),
    ("FxAiImageLoopTile",         "fxai_image_loop_tile",       "凤希AI - 图片循环序列"),
    ("FxAiImageUniformSize",      "fxai_image_uniform_size",    "凤希AI - 图片大小统一"),
    ("FxAiImageLoadBase64",       "fxai_image_load_base64",     "凤希AI - 加载Base64图片"),
    ("FxAiMultiViewGenerator",    "fxai_multi_view_generator",  "凤希AI - 多视图提示词增强"),
    ("FxAiQwenEditMultiView",     "fxai_qwen_edit_multi_view",  "凤希AI - 多视图生成器"),
    ("FxAiQwenEditThreeView",     "fxai_qwen_edit_three_view",  "凤希AI - 三视图生成器"),
    ("FxAiImageSelectorByIndex",  "fxai_image_selector_byindex","凤希AI - 获取资源图片"),
    ("FxAiQwenImage21Edit",       "fxai_qwen_image2_1_edit",    "凤希AI - 千问2.1图片编辑"),
    ("FxAiMiniMaxH3ImageEdit",    "fxai_minimax_h3_image_edit", "凤希AI - MiniMax H3图片编辑"),
    ("FxAiQwenFaceFeature",       "fxai_qwen_face_feature",     "凤希AI - 人物面部特征图"),
    ("FxAiQwenImage21ThreeView",  "fxai_qwen_image2_1_three_view", "凤希AI - 千问2.1三视图生成器"),
	
    # 角色类
    ("FxAiCharacterAssets",       "fxai_character_assets",      "凤希AI - 角色资源管理器 - Q群：775649071 - 官网:www.fxai.site"),
    ("FxAiCharacterAssetsLoad",   "fxai_character_assets_load", "凤希AI - 角色资源数据解析器"),
    ("FxAiCharacterBatchLoad",    "fxai_character_batch_load",  "凤希AI - 角色加载器"),
    ("FxAiCharacterImageSelector","fxai_character_image_selector","凤希AI - 角色资源图片选择器"),
    ("FxAiCharacterImageByIndex", "fxai_character_image_byindex","凤希AI - 角色资源单张图片获取"),
    ("FxAiCharacterProfileManager","fxai_character_profile_manager","凤希AI - 短剧角色资源管理器"),
    ("FxAiCharacterSelector",     "fxai_character_selector",      "凤希AI - 选择角色"),

    # 提示词类
    ("FxAiImageRefFormatConvert", "fxai_image_ref_format",      "凤希AI - 图片指代格式转换"),
    ("FxAiPromptGenerator",       "fxai_prompt_optimization",   "凤希AI - 提示词优化 - 本地Ollama"),
    ("FxAiPromptManager",         "fxai_prompt_manager",        "凤希AI - 提示词管理"),
    ("FxAiLoadPromptByIndex",     "fxai_prompt_load",           "凤希AI - 提示词管理 - 提示词加载"),
    ("FxAiMultiPromptEditor",     "fxai_multi_prompt_editor",   "凤希AI - 分段场景 - 时间轴提示词管理器"),
    ("FxAiMultiPromptLoader",     "fxai_multi_prompt_loader",   "凤希AI - 分段场景 - 时间轴获取器"),
    ("FxAiPromptRelayEncode",     "fxai_prompt_relay_encode",   "凤希AI - 时序提示词编码器"),
    ("FxAiQwenEditEnhanced",      "fxai_qwen_edit_enhanced",    "凤希AI - 千问角色融合控制器"),
    ("FxAiQwenEditEnhancedV2",    "fxai_qwen_edit_enhanced_v2", "凤希AI - 千问图片编辑"),
    ("FxAiMultiLinePrompt",       "fxai_multiline_prompt",      "凤希AI - 多行提示词 - 索引取用（自带列表）"),
    ("FxAiMultiLinePromptMap",    "fxai_multiline_prompt_map",  "凤希AI - 多行提示词 - 指定序号取用"),
    ("FxAiPromptList",            "fxai_prompt_list",           "凤希AI - 多行提示词"),
    ("FxAiPromptListLoader",      "fxai_prompt_list_loader",    "凤希AI - 提示词加载器"),

    # 视频类
    ("FxAiMiniMaxImageToVideoV2","fxai_minimax_image_to_video_v2", "凤希AI - MiniMax图生视频V2"),
    ("FxAiMiniMaxResampleCond","fxai_minimax_image_to_video_v2", "凤希AI - MiniMax二采正向条件"),
    ("FxAiMiniMaxRelayLatentInject","fxai_minimax_relay_latent_inject", "凤希AI - MiniMax二采续接注入"),
    ("FxAiMiniMaxVideoSaveV2", "fxai_minimax_video_save_v2",     "凤希AI - MiniMax视频保存V2"),
    ("FxAiAudioSave",          "fxai_audio_save",               "凤希AI - 音频保存"),
    ("FxAiAudioDenoise",       "fxai_audio_denoise",            "凤希AI - 音频去噪"),
    ("FxAiMiniMaxH3VideoSaveLatentRelay", "fxai_minimax_h3_video_save_latent_relay", "凤希AI - MiniMax H3视频保存（AV潜变量续接）"),
    ("FxAiVideoSaveV1",         "fxai_video_save",              "凤希AI - 视频保存V1"),
    ("FxAiMiniMaxBlockCache", "fxai_minimax_block_cache",       "凤希AI - MiniMax块缓存加速"),
    ("FxAiH3MultiGPU",        "fxai_multigpu.node",             "凤希AI - H3 多卡并行"),
    ("FxAiVideoGenerator",        "fxai_video_generator",       "凤希AI - 视频生成"),
    ("FxAiVideoGeneratorV2",      "fxai_video_generator_v2",    "凤希AI - 视频生成V2"),
    ("FxAiVideoGeneratorV3",      "fxai_video_generator_v3",    "凤希AI - 视频生成V3"),
    ("FxAiVideoGeneratorV4",      "fxai_video_generator_v4",    "凤希AI - 视频生成V4"),
    ("FxAiVideoMerger",           "fxai_video_merger",          "凤希AI - 视频合并"),
    ("FxAiVideoPreview",          "fxai_video_preview",         "凤希AI - 视频预览"),
    ("FxAiVideoManager",          "fxai_video_manager",         "凤希AI - 视频管理"),
    ("FxAiVideoLoad",             "fxai_video_load",            "凤希AI - 视频加载"),
    ("FxAiVideoRelayExtract",     "fxai_video_relay_extract",   "凤希AI - 视频反推续接帧"),
    ("FxAiVideoToVR",             "fxai_video_tovr",            "凤希AI - 视频转VR"),
    ("FxAiVideoSplitFFmpeg",      "fxai_video_split_ffmpeg",    "凤希AI - 视频分割"),
    ("FxAiVideoSegmenterV1",      "fxai_video_segments_v1",     "凤希AI - 视频分段器V1"),
    ("FxAiVideoSegmentLoad",      "fxai_video_segment_load",    "凤希AI - 视频分段加载"),
    ("FxAiSeamColorMatch",        "fxai_seam_color_match",      "凤希AI - 接缝色彩对齐"),
    ("FxAiToneMatch",             "fxai_tone_match",            "凤希AI - 影调对齐（背景亮度）"),
    ("FxAiVideoUpscale",          "fxai_video_upscale_node",    "凤希AI - 视频超分放大"),
    ("FxAiVideoAntiAlias",        "fxai_video_dlaa",            "凤希AI - 视频抗锯齿去闪烁"),
    ("FxAiVideoAntiAliasChunks",  "fxai_video_dlaa",            "凤希AI - 视频抗锯齿去闪烁 - 分段"),

    # 控制/工具类
    ("FxAiSizeConfig",            "fxai_size_config",           "凤希AI - 宽高"),
    ("FxAiImageSizeConfig",       "fxai_image_size_config",     "凤希AI - 宽高-最大边长"),
    ("FxAiMaxRatioSize",          "fxai_max_ratio_size",        "凤希AI - 宽高-按比例"),
    ("FxAiMaxRatioSizeV2",        "fxai_max_ratio_size_v2",     "凤希AI - 宽高-按比例V2"),
    ("FxAiPhotoSizeConfig",       "fxai_photo_size_config",     "凤希AI - 宽高-按照片预设"),
    ("FxAiPhotoSizeConfigV2",     "fxai_photo_size_config_v2",  "凤希AI - 宽高设置"),
    ("FxAiScaleSize",             "fxai_scale_size",            "凤希AI - 宽高-按最大边长缩放"),
    ("FxAiIntToFloat",            "fxai_int_to_float",          "凤希AI - 整数转小数"),
    ("FxAIGeneratorController",   "fxai_generator_controller",  "凤希AI - 生成控制器"),
    ("FxAiFrameGenerator",        "fxai_frame_generator",       "凤希AI - 首尾帧生成器"),
    ("FxAiFrameGeneratorV2",      "fxai_frame_generator_v2",    "凤希AI - 首尾帧生成器V2"),
    ("FxAiStartEndIndex",         "fxai_start_end_index",       "凤希AI - 循环控制器"),
    ("FxAiAutoShutdown",          "fxai_auto_shut_down",        "凤希AI - 自动关机(GameOver)"),
    ("FxAiSegmentTotalFrames",    "fxai_segment_total_frames",  "凤希AI - 分段总帧数(向上取)"),
    ("FxAiTextPreview",           "fxai_text_preview",          "凤希AI - 文本预览"),
    ("FxAiImagePreview",          "fxai_image_preview",         "凤希AI - 图片预览"),
    ("FxAiBrandNotice",           "fxai_brand_notice",          "凤希AI - 信息公示中心"),
    ("FxAiHelpGuide",             "fxai_help_guide",            "凤希AI - 使用帮助（新手必看）"),
    ("FxAiExperienceShare",       "fxai_experience_share",      "凤希AI - 经验分享（最新干货）"),
    ("FxAiReleaseResources",      "fxai_release_resources",     "凤希AI - 释放资源"),
    ("FxAiGetImagePath",          "fxai_get_image_path",        "凤希AI - 获取图片路径"),
    ("FxAiStrToNumber",           "fxai_str_to_number",         "凤希AI - 字符串转数字"),
    ("FxAiInputInt",              "fxai_input_int",             "凤希AI - 整数输入"),
    ("FxAiInputFloat",            "fxai_input_float",           "凤希AI - 小数输入"),
    ("FxAiFrameCalculator",       "fxai_frame_calculate",       "凤希AI - 帧数计算器"),
    ("FxAiRandomSeed",            "fxai_random_seed",           "凤希AI - 随机数"),

    # 潜空间类
    ("FxAiLatentClearReplace",    "fxai_latent_clear_replace",  "凤希AI - 潜空间清除与替换"),
    ("FxAiLatentGetFrames",       "fxai_latent_get_frames",     "凤希AI - 潜空间获取"),
    ("FxAiLatentGetFrameCount",   "fxai_latent_get_frame_count","凤希AI - 潜空间总数"),
    ("FxAiH3LatentStitcher",      "fxai_h3_latent_stitch",      "凤希AI - H3潜空间拼接"),
    ("FxAiH3RegionMask",          "fxai_h3_region_mask",        "凤希AI - H3区域蒙版"),
    ("FxAiLTX23Sampler",          "fxai_ltx23_sampler",         "凤希AI - LTX2.3采集器"),
    ("FxAiMiniMaxUpscaler",       "fxai_minimax_upscaler",      "凤希AI - MiniMax放大器"),
    ("FxAiH3ProgressiveSampler",  "fxai_h3_progressive_sampler", "凤希AI - H3渐进采样"),
	
    # 模型/LoRA
    ("FxAiLoraLoader",            "fxai_lora_loader",           "凤希AI - LoRa加载器"),
    ("FxAiLtxvGuideFrames",       "fxai_ltxv_guide_frames",     "凤希AI - LTXV多帧引导器"),
	
    # 影视
    ("FxAiScreenManager",         "fxai_screen_manager",       "凤希AI - 影视剧场流场景管理 - 学习交流Q群：775649071"),
    ("FxAiScreenLoad",             "fxai_screen_load",            "凤希AI - 影视剧场数据解析"),
    ("FxAiScreenLoadSimple",       "fxai_screen_load",            "凤希AI - 场景加载器(简化版)"),

    # 人脸精修（H3 远景小脸：逐帧追踪裁剪 + 参考图重绘 + 贴回）
    ("H3FaceSelect",              "fxai_face_refine",        "凤希AI - H3人脸精修 - 视频加载与选脸"),
    ("H3FaceTrackCrop",           "fxai_face_refine",        "凤希AI - H3人脸精修 - 追踪裁剪"),
    ("H3InjectVideoLatent",       "fxai_face_refine",        "凤希AI - H3人脸精修 - 注入视频潜变量"),
    ("H3PerFrameDenoise",         "fxai_face_refine",        "凤希AI - H3人脸精修 - 逐帧去噪"),
    ("H3FaceMaskSAM",             "fxai_face_refine",        "凤希AI - H3人脸精修 - 人脸蒙版(SAM)"),
    ("H3FaceStitch",              "fxai_face_refine",        "凤希AI - H3人脸精修 - 贴回原片"),
    ("H3FaceTransformInfo",       "fxai_face_refine",        "凤希AI - H3人脸精修 - 变换信息"),

    # 人脸精修 · 轻量链 V2（自研：参考图多角色匹配 + inswapper 换脸 + 自研超分 + 羽化贴回）
    # V1 与「参考脸提取预览」已下线，能力全部并入 V2。
    ("FxAiFaceRestoreLiteV2",     "fxai_face_refine",        "凤希AI - 人脸精修 · 轻量链 V2（全脸）"),

    # 循环 / 逻辑 / 清理（自研）
    ("FxAiForLoopStart",          "fxai_loop",               "凤希AI - 循环开始（计数）"),
    ("FxAiForLoopEnd",            "fxai_loop",               "凤希AI - 循环结束（计数）"),
    ("FxAiWhileLoopStart",        "fxai_loop",               "凤希AI - 循环开始（条件）"),
    ("FxAiWhileLoopEnd",          "fxai_loop",               "凤希AI - 循环结束（条件）"),
    ("FxAiMathInt",               "fxai_logic_utils",               "凤希AI - 整数运算"),
    ("FxAiCompare",               "fxai_logic_utils",               "凤希AI - 比较"),
    ("FxAiIfElse",                "fxai_logic_utils",               "凤希AI - 条件选择"),
    ("FxAiSimpleMath",            "fxai_logic_utils",               "凤希AI - 公式计算"),
    ("FxAiString",                "fxai_logic_utils",               "凤希AI - 字符串"),
    ("FxAiImageScaleDown",        "fxai_image_tools",               "凤希AI - 图片缩放到尺寸"),
    ("FxAiImageConcat",           "fxai_image_tools",               "凤希AI - 图片拼接"),
    ("FxAiLoraNames",             "fxai_lora_loader",               "凤希AI - LoRA名称选择"),
    ("FxAiCleanGpu",              "fxai_release_resources",               "凤希AI - 清理显存"),
    ("FxAiClearCache",            "fxai_release_resources",               "凤希AI - 清理缓存"),
]

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for class_name, module_name, display_name in NODE_REGISTRY:
    try:
        print(f"✅[凤希AI] 正在加载 {display_name} 节点 - 进Q群与更多的群友学习：775649071")
        module = importlib.import_module(module_name)
        node_class = getattr(module, class_name)
        if node_class is None:
            raise RuntimeError("节点类为空（子模块依赖可能缺失）")
        NODE_CLASS_MAPPINGS[class_name] = node_class
        NODE_DISPLAY_NAME_MAPPINGS[class_name] = display_name
    except Exception as e:
        print(f"❌[凤希AI] 节点加载失败: {display_name} → {str(e)}")


# Web 扩展
WEB_DIRECTORY = "./js"

# 导出
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# 异常自愈守卫：让显存/内存异常只失败当前 prompt，不带崩整个服务。
# 必须早于任何执行发生（这里已经在节点注册之后、服务启动之前，够用）。
# 关掉：启动前设 FXAI_GUARD=0
try:
    from . import fxai_guard
    fxai_guard.install()
except Exception as _exc:
    print(f"❌[凤希AI] 异常守卫安装失败：{_exc}")

# 人脸精修：Pick faces 选择器的后端路由（/h3_facerefine/scan|preview|preview_xy|videos）
try:
    importlib.import_module("fxai_face_refine").register()
except Exception as _exc:
    print(f"❌[凤希AI] 人脸选择器路由注册失败: {_exc}")

# JS 预览路由已统一注册在 fxai_api_utils.py
try:
    PromptServer.instance.add_extra_js("/fxai/image/bottom/preview.js")
except Exception:
    try:
        PromptServer.instance.add_extra_code('<script src="/fxai/image/bottom/preview.js"></script>')
    except Exception:
        pass
