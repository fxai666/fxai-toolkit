import torch
import comfy.utils
import node_helpers
import comfy.model_management
from fxai_image_ref_format import convert_refs

CANVAS_MULTIPLE = 32
IMAGE_REF_SHORT_EDGE = 1024
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048


def _size_short_edge(width, height, low, high):
    scale = min(max(min(width, height), low), high) / min(width, height)
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


def _resize_to(image, size):
    if (image.shape[2], image.shape[1]) == size:
        return image[..., :3]
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, size[0], size[1], "lanczos", "disabled")
    return samples.movedim(1, -1)


class FxAiMiniMaxH3ImageEdit:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "正向提示词": ("STRING", {"forceInput": True}),
                "宽度": ("INT", {"default": 1920, "min": 512, "max": 8192, "step": 16}),
                "高度": ("INT", {"default": 1080, "min": 512, "max": 8192, "step": 16}),
            },
            "optional": {
                "负向提示词": ("STRING", {"forceInput": True}),
                "图片列表": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("正向条件", "负向条件", "潜空间")
    FUNCTION = "encode"
    CATEGORY = "凤希AI/图片"

    def encode(self, clip, vae, 正向提示词, 宽度, 高度, 负向提示词=None, 图片列表=None):
        vision_images = []
        refs = []

        if 图片列表 is not None:
            if isinstance(图片列表, list):
                img_list = 图片列表
            else:
                img_list = [图片列表[i:i + 1] for i in range(图片列表.shape[0])]

            for img in img_list:
                if img is None:
                    continue
                size = (img.shape[2], img.shape[1])
                vision_images.append(_resize_to(img, _size_short_edge(*size, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE)))
                z = vae.encode(_resize_to(img, _size_short_edge(*size, IMAGE_REF_SHORT_EDGE, IMAGE_REF_VAE_MAX_SHORT_EDGE)))
                refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})

        prompt = convert_refs(正向提示词, "<Picture N>")
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision_images, picture_label="Picture %d: "))
        if refs:
            positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": refs})

        negative = []
        for t in positive:
            d = t[1].copy()
            for key in ("pooled_output", "conditioning_lyrics", "conditioning_scale", "direct_context"):
                if d.get(key) is not None:
                    d[key] = torch.zeros_like(d[key])
            negative.append([torch.zeros_like(t[0]), d])

        latent = torch.zeros([1, 24, 1, 高度 // 16, 宽度 // 16], device=comfy.model_management.intermediate_device())
        return (positive, negative, {"samples": latent})
