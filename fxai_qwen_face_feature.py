import torch
import math
import comfy.utils
import node_helpers
import comfy.model_management

DEFAULT_NEGATIVE = "丑陋，模糊，低分辨率，最差质量，低质量，JPEG伪影，解剖结构错误，畸形，毁容，突变，多余肢体，多余手臂，多余腿，畸形肢体，手部画得差，手部畸形，多余手指，缺少手指，手指缺失，手指融合，脸部画得差，脸部畸形，毁容的脸，斗鸡眼，长脖子，多余的眼睛，边框，画框，平铺重复，画得差，出框，错误，画面裁切，畸形的身体，杂乱背景，过度滤镜，画面暗沉发黑"

# image1 = 参考头像，image2 = 人物图片
# 🔴 参考头像只取第一张：图片列表第一张约定是人物头像（锁脸）；后面的服装/配饰参考图
#    已经在「三/四视图」支路合并进人物图片了，特写不再看它们。多张头像一起进来的话
#    <image2> 会被顶成衣服图、人物图片被挤到 <image3> 之后，固定提示词根本引用不到。
POSITIVE_WITH_AVATAR = "保持<image1>人物的面部特征不变，给<image1>穿上<image2>的衣服并保持与<image2>一致的发型及饰品，生成的正面头部特写图，纯白色背景。"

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


def _to_image_list(img):
    if isinstance(img, list):
        return img
    return [img[i:i+1] for i in range(img.shape[0])]


def _first_image(img):
    """取图片列表里的第一张（None / 空表 → None）。"""
    if img is None:
        return None
    for item in _to_image_list(img):
        if item is not None:
            return item
    return None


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
                # 🔴 自定义正向提示词：仅在传入参考头像时生效；留空走系统默认，填了就以它为主。
                #    没传参考头像时本输入被忽略，一律走 POSITIVE_NO_AVATAR。
                #    Qwen-Image-Edit 的参考图走 reference_latents 注入，提示词不写 <imageN> 也能带上参考图；
                #    写 <image1>（参考头像/锁脸）、<image2>（人物图片/穿搭）可精确指定引用关系。
                "提示词": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "仅在传入参考头像时生效：留空=系统默认，填写=以本提示为主（<image1>=参考头像，<image2>=人物图片）；无头像时忽略本输入",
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

        # 🔴 自定义提示词优先：去空白后非空就以它为主，留空才回退到系统默认。
        #    生效门槛：只在传入参考头像时才采用；无头像时本输入被忽略，一律走 POSITIVE_NO_AVATAR。
        自定义提示词 = (提示词 or "").strip()

        # 🔴 参考头像只取第一张＝人物头像（锁脸）；穿搭/饰品一律从人物图片（三/四视图产物）取。
        首张头像 = _first_image(参考头像)
        首张人物 = _first_image(人物图片)

        # 有参考头像：image1=头像，image2=人物图片；无头像：image1=人物图片
        if 首张头像 is not None:
            正向提示词 = 自定义提示词 or POSITIVE_WITH_AVATAR
            ordered = [首张头像]
            if 首张人物 is not None:
                ordered.append(首张人物)
            多余 = len(_to_image_list(参考头像)) - 1
            if 多余 > 0:
                print(f"[凤希AI] 锚脸特写：参考头像传入 {多余 + 1} 张，只取第一张锁脸，其余 {多余} 张舍弃（穿搭已由人物图片带出）")
            if 自定义提示词:
                print("[凤希AI] 人物面部特征图：使用自定义提示词（已覆盖系统默认）")
        else:
            # 🔴 没传参考头像：自定义提示词不生效，固定走系统默认
            正向提示词 = POSITIVE_NO_AVATAR
            ordered = [首张人物] if 首张人物 is not None else []
            if 自定义提示词:
                print("[凤希AI] 人物面部特征图：未传参考头像，忽略自定义提示词，走系统默认")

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
