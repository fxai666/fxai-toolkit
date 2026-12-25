import torch
import math
import comfy.utils
import node_helpers
import comfy.model_management

DEFAULT_NEGATIVE = "丑陋，模糊，低分辨率，最差质量，低质量，JPEG伪影，解剖结构错误，畸形，毁容，突变，多余肢体，多余手臂，多余腿，畸形肢体，手部画得差，手部畸形，多余手指，缺少手指，手指缺失，手指融合，脸部画得差，脸部畸形，毁容的脸，斗鸡眼，长脖子，多余的眼睛，边框，画框，平铺重复，画得差，出框，错误，画面裁切，畸形的身体，杂乱背景，过度滤镜，画面暗沉发黑"

# image1 = 人物图片（主图），image2 = 参考头像（五官参考）
POSITIVE_WITH_AVATAR = ("以<image1>人物造型为准，参考<image2>的面部五官与脸型特征。完整保留<image1>的发型、发色、刘海、妆容、唇色以及头部佩戴的帽子、头饰、光环、耳饰、颈饰（有就画，没有就绝对不要出现），生成正面头部特写图，取景至胸部以上，头部与面部占满画面，纯白色背景。")

# 无参考头像：仅人物图片，反生成人物面部特征图
POSITIVE_NO_AVATAR = "根据<image1>中人物的形象，生成该人物的正面头部特写人物面部特征图，面部特征与<image1>保持一致，纯白色背景。"


def _prepare_image(img, 宽度):
    samples = img[:1].movedim(-1, 1)
    ratio = samples.shape[3] / samples.shape[2]

    target_w = round(math.sqrt(宽度 * 宽度 * ratio) / 32) * 32
    target_h = round(math.sqrt(宽度 * 宽度 / ratio) / 32) * 32
    target_w, target_h = max(32, target_w), max(32, target_h)

    if (target_w, target_h) == (samples.shape[3], samples.shape[2]):
        s = img[:1]
    else:
        s = comfy.utils.common_upscale(samples, target_w, target_h, "lanczos", "disabled").movedim(1, -1)

    rgb = s[:, :, :, :3]
    if s.shape[-1] > 3:
        rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])
    return rgb, s


def _first_image(img):
    """直接取第一张（None / 空表 → None）。"""
    if img is None:
        return None
    if isinstance(img, list):
        return img[0] if img else None
    return img[:1]


class FxAiQwenFaceFeature:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "宽度": ("INT", {"default": 1024, "min": 512, "max": 4096, "step": 32}),
                "高度": ("INT", {"default": 1024, "min": 512, "max": 4096, "step": 32}),
            },
            "optional": {
                # 🔴 自定义正向提示词：仅在传入参考头像时生效；留空=仅系统默认，填写=系统默认+本输入。
                #    适合补充随角色变化的妆容/唇色描述，固定锚脸约束始终由 POSITIVE_WITH_AVATAR 兜底。
                #    没传参考头像时本输入被忽略，一律走 POSITIVE_NO_AVATAR。
                #    Qwen-Image-Edit 的参考图走 reference_latents 注入，提示词不写 <imageN> 也能带上参考图；
                #    写 <image1>（人物图片/主图）、<image2>（参考头像/锁脸）可精确指定引用关系。
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "留空=系统默认；填写=系统默认+本输入。仅传入参考头像时生效，<image1>=人物图片，<image2>=参考头像",
                }),
                "人物图片": ("IMAGE",),
                "参考头像": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("正向条件", "负向条件", "潜空间")
    FUNCTION = "encode"
    CATEGORY = "凤希AI/图片"

    def encode(self, clip, vae, 宽度, 高度, 提示词="", 人物图片=None, 参考头像=None):
        负向提示词 = DEFAULT_NEGATIVE
        自定义提示词 = (提示词 or "").strip()

        # 人物图片 = <image1> 默认主图；有参考头像才追加为 <image2> 锁五官，并追加自定义提示词
        首张人物 = _first_image(人物图片)
        首张头像 = _first_image(参考头像)
        ordered = [首张人物] if 首张人物 is not None else []

        正向提示词 = POSITIVE_NO_AVATAR

        if 首张头像 is not None:
            正向提示词 = POSITIVE_WITH_AVATAR + 自定义提示词 if 自定义提示词 else POSITIVE_WITH_AVATAR
            ordered.append(首张头像)

        ref_latents = []
        images_vl = []

        for img in ordered:
            rgb, s = _prepare_image(img, 宽度)
            images_vl.append(rgb)
            ref_latents.append(vae.encode(s))

        # keep_vision：仅当「有图且未编码成 reference_latents」时保留 vision token。
        keep_vision = bool(len(ref_latents) == 0 and len(images_vl) > 0)
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(正向提示词, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(负向提示词, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))

        if len(ref_latents) > 0:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)

        latent = torch.zeros([1, 64, 高度 // 16, 宽度 // 16], device=comfy.model_management.intermediate_device())
        return (positive, negative, {"samples": latent})
