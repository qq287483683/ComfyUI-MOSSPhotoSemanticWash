"""PhotoSemanticWash (MOSS 人像版)

从 Krea2 Moodboard 移植：保留「视觉 token + strength 收缩」的思路，
去掉 indirect / 12 头拆分 / Krea2 专属模板与 token id 推算，
改成用「灰图差分」定位视觉段，因此对 MOSS(qwen35) 与 Qwen3-VL 都成立。

参数只有 6 个：vision_px / strength / extract / position / style_directive /
reference_processing。没有人像用不到的 indirect，也没有 pool / shuffle——
人像洗图一旦抽稀或打乱，衣服、鞋、配饰、姿势会掉。
"""
import math

import comfy.utils
import torch

VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"

STYLE_DIRECTIVE = (
    " Use the reference image only as a style guide: adopt its color palette,"
    " lighting, texture, tone and overall mood, but do not copy its subjects,"
    " people, objects, layout or composition. "
)
SUBJECT_DIRECTIVE = (
    " Use the reference image as a subject guide: depict the same subject and"
    " composition, while the text description controls the style, medium and"
    " look. "
)
BOTH_DIRECTIVE = (
    " Use the reference image as a combined guide: keep its subject, pose and"
    " composition, and also adopt its palette, lighting, texture and overall"
    " look. "
)

CROP_ORDERS = {
    2: (2, 0, 3, 1),
    4: (10, 3, 12, 5, 0, 15, 6, 9, 2, 13, 4, 11, 8, 1, 14, 7),
}


def _expand_crops(images, n):
    crops = []
    order = CROP_ORDERS.get(n) or tuple(range(n * n))
    for image in images:
        h, w = image.shape[1] // n, image.shape[2] // n
        grid = [image[:, r * h:(r + 1) * h, c * w:(c + 1) * w] for r in range(n) for c in range(n)]
        crops.extend(grid[i] for i in order)
    return crops


def _rows_of(samples):
    """Vision rows the tower produces for one image tensor (1,H,W,3)."""
    h, w = int(samples.shape[1]), int(samples.shape[2])
    rh = max(1, int(round(h / 32.0)))
    rw = max(1, int(round(w / 32.0)))
    return rh, rw, rh * rw


def _encode(clip, text, images_vl):
    tokens = clip.tokenize(text, images=images_vl) if images_vl else clip.tokenize(text)
    return tokens


def _first_seq(tokens):
    for key in tokens:
        data = tokens[key]
        if isinstance(data, list) and data and isinstance(data[0], list):
            return data[0]
    return None


def _locate_span(clip, text, images_vl, cond, total):
    """灰图差分定位视觉段起点：两段编码的文本部分相同，只有图像行会变。"""
    greys = []
    for img in images_vl:
        greys.append(torch.full_like(img, 0.5))
    try:
        other = clip.encode_from_tokens_scheduled(_encode(clip, text, greys))
    except Exception as exc:  # noqa: BLE001
        print(f"[PhotoSemanticWash] 灰图编码失败：{exc}")
        return None
    if not other:
        return None
    b = other[0][0]
    if b.shape != cond.shape:
        return None
    diff = (b[0] - cond[0]).abs().mean(dim=-1)
    thr = max(1e-6, float(diff.max()) * 0.05)
    idx = (diff > thr).nonzero()
    if idx.numel() == 0:
        return None
    start = int(idx[0, 0])
    if start + total > cond.shape[1]:
        return None
    return start


def _mix(cond, start, total, strength, extract):
    out = cond.clone()
    span = out[:, start:start + total]
    mu = span.mean(dim=1, keepdim=True)
    sigma = span.std(dim=1, keepdim=True) + 1e-6
    style_t = torch.cat([mu, mu + sigma, mu - sigma], dim=1)
    style_t = style_t[:, torch.arange(total, device=span.device) % 3]
    subject_t = (span - mu) / sigma
    if extract == "subject":
        target = subject_t
    elif extract == "style":
        target = style_t
    else:  # both：构图与风格各取一半
        target = 0.5 * subject_t + 0.5 * style_t
    out[:, start:start + total] = strength * span + (1.0 - strength) * target
    return out


class PhotoSemanticWash:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "接 MOSS / Qwen-Image 2.1 的文本编码器（含视觉塔），参考图就是经由它变成视觉 token 的"}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True,
                                      "tooltip": "你的描述词。参考图的视觉 token 会拼在这段文字里一起编码，所以文字负责风格与细节，图负责主体与构图"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "1.0 = 完整保真（人像推荐）；调低往均值收缩，做更精致但仍同人"}),
                "vision_px": ("INT", {"default": 1536, "min": 0, "max": 4096, "step": 32,
                                      "tooltip": "送进视觉塔的长边上限。人像 1536 起步，0 = 不缩放"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "参考图；不接就是纯文本编码"}),
                "extract": (["subject", "style", "both"], {"default": "subject",
                                                            "tooltip": "subject 保人物与构图；style 只取色调/光线/质地；both 两个都要（构图+风格，低 strength 时各取一半）"}),
                "position": (["before", "after"], {"default": "before",
                                                   "tooltip": "视觉 token 放在提示词前或后；after 更不容易泄漏内容"}),
                "style_directive": ("BOOLEAN", {"default": True,
                                                "tooltip": "是否插入“把图当主体/风格参考”的指令句"}),
                "reference_processing": (["full", "2x2 crops", "4x4 tiles"], {"default": "full",
                                                                             "tooltip": "切块会破坏构图，人像一般用 full"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "semantic wash"

    def encode(self, clip, prompt, strength, vision_px, image=None,
               extract="subject", position="before", style_directive=True,
               reference_processing="full"):
        images = []
        if image is not None:
            images = [image[b:b + 1] for b in range(image.shape[0])]

        if not images:
            return (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),)

        if reference_processing == "2x2 crops":
            images = _expand_crops(images, 2)
        elif reference_processing == "4x4 tiles":
            images = _expand_crops(images, 4)

        images_vl = []
        total = 0
        for img in images:
            samples = img.movedim(-1, 1)
            h, w = samples.shape[2], samples.shape[3]
            if vision_px and max(h, w) > vision_px:
                scale_by = vision_px / max(h, w)
                samples = comfy.utils.common_upscale(samples, round(w * scale_by), round(h * scale_by),
                                                     "area", "disabled")
            t = samples.movedim(1, -1)[:, :, :, :3]
            images_vl.append(t)
            total += _rows_of(t)[2]

        directive = ""
        if style_directive:
            directive = {"subject": SUBJECT_DIRECTIVE,
                         "style": STYLE_DIRECTIVE,
                         "both": BOTH_DIRECTIVE}.get(extract, SUBJECT_DIRECTIVE)

        vision_prompt = VISION_BLOCK * len(images_vl)
        text = (vision_prompt + directive + prompt) if position == "before" else (prompt + directive + vision_prompt)

        tokens = _encode(clip, text, images_vl)
        if _first_seq(tokens) is None:
            print("[PhotoSemanticWash] tokenizer 未接受图像，回退为纯文本")
            return (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),)

        conditioning = clip.encode_from_tokens_scheduled(tokens)
        out = []
        for cond, extras in conditioning:
            new_extras = extras.copy()
            new_extras.pop("attention_mask", None)
            c = cond
            if strength < 0.999 and total > 0:
                start = _locate_span(clip, text, images_vl, cond, total)
                if start is None:
                    print("[PhotoSemanticWash] 未定位到视觉段，保持原条件")
                else:
                    c = _mix(cond, start, total, float(strength), extract)
            out.append([c, new_extras])
        print(f"[PhotoSemanticWash] vision {total} tok | vision_px {vision_px} | strength {strength} | {extract}")
        return (out,)


NODE_CLASS_MAPPINGS = {"PhotoSemanticWash": PhotoSemanticWash}
NODE_DISPLAY_NAME_MAPPINGS = {"PhotoSemanticWash": "PhotoSemanticWash (MOSS人像版)"}
