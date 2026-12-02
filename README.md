# ComfyUI-MOSSPhotoSemanticWash

把 **Krea 2 Moodboard** 的“参考图当条件”思路，移植成一个人像专版节点：参考图不进 VAE，
而是由文本编码器里的视觉塔切成 32×32 的视觉 token，和提示词拼在同一条序列里一起编码。
文字负责风格与细节，图负责主体与构图。

- 节点名：`PhotoSemanticWash (MOSS 人像版)`（注册名 `PhotoSemanticWash`）
- 分类：`semantic wash`
- 输出：单个 `CONDITIONING`

## 为什么不是直接用 Krea2 原版

`moodboard.py` 里有 4 处写死了 Krea2 专属的东西，换到 MOSS / Qwen-Image 2.1 的编码器上会报错或静默出错：

| 原版写法 | 本节点 |
|---|---|
| `clip.tokenize(..., llama_template=KREA2_TEMPLATE)` | 不传模板，用 CLIP 自己的 |
| `tokens["qwen3vl_4b"]` 硬编码键名 | 取第一个有效序列 |
| 用 `IM_START=151644 / USER=872 / VISION_START=151652` 推算视觉段行号 | **灰图差分**：同文字配真图、配全灰图各编码一次，比出差异起点 |
| `reshape(b, seq, 12, fused//12)` 拆 12 头 | 去掉，直接按行 `mean / std` |

`strength` 的原始语义完整保留：`1.0` 原样不动；往下调时把视觉行往 `mu` / `mu±sigma` 上收缩，
信息变少但不删 token（这是原作者的“information knob”，不是幅度旋钮）。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `clip` | — | 接 MOSS / Qwen-Image 2.1 的文本编码器（含视觉塔） |
| `prompt` | — | 描述词；视觉 token 会拼进这段文字一起编码 |
| `strength` | `1.0` | 1.0 完整保真；调低往均值收缩，做“同一个人但更精致” |
| `vision_px` | `1536` | 送进视觉塔的长边上限，`0` = 不缩放，上限 4096 |
| `image` | — | 参考图；不接就是纯文本编码 |
| `extract`（subject / style / both） | `subject` | `subject` 保人物与构图；`style` 只取色调/光线/质地；`both` 两个都要 |
| `position` | `before` | 视觉 token 在提示词之前或之后；`after` 更不容易泄漏内容 |
| `style_directive` | `true` | 是否插入“把图当主体/风格参考”的英文指令句 |
| `reference_processing` | `full` | `2x2 crops` / `4x4 tiles` 会把整图切块并乱序重排——人像会掉构图，别用 |

比 Krea2 原版少了 `indirect`（编码后删视觉行，纯风格迁移用）和 `image2`（双参考图）。

## 关于 vision_px：人像别调太小

同样的 `vision_px` 对应不同的 token 数：

| vision_px | 缩放后尺寸 | 视觉 token |
|---|---|---|
| 384 | 320×448 | 14×10 = 140 |
| 768 | 672×896 | 28×21 = 588 |
| 1024 | 896×1184 | 37×28 = 1036 |
| 1536 | ≈1152×1536 | 48×36 = 1728 |

一整套过膝靴在 384 下只占 3–5 格，很容易被“腿”吃掉；1024 以上才够靴筒、靴口、麂皮/亮皮质感各自拿到独立 token。
**丢鞋、丢配饰基本不是采样的问题，是 token 不够。**

## 安装

```bash
cd ComfyUI/custom_nodes
git clone <this repo> ComfyUI-MOSSPhotoSemanticWash
```

重启 ComfyUI，在 **新建节点 → semantic wash** 里找 `PhotoSemanticWash (MOSS 人像版)`。

## 用法

```
CLIPLoader(MOSS 或 qwen_image) ──┐
                                 ├─ PhotoSemanticWash ── KSampler(positive)
LoadImage ───────────────────────┘
DF_Text_Box / 任意提示词 ────────┘
```

`negative` 走普通 `CLIPTextEncode` 即可。

## 已验证 / 未验证

- ✅ 在 ComfyUI 0.43.1 + MOSS Base/SFT(bf16) + Qwen-Image 2.1 文本编码器上注册、编码、出图正常
- ✅ 灰图差分在 MOSS(qwen35) 与 Qwen3-VL 两种 tokenizer 下都能定位视觉段
- ⚠️ `reference_processing` 的 2×2 / 4×4 未做人像场景调优（默认 `full`）
- ⚠️ 只测过单图；多图请用 `image` 重复接入或等后续版本

## License

MIT

### `extract` 三档怎么选

| 档位 | 指令句 | `strength` < 1 时的目标 |
|---|---|---|
| `subject` | 当**主体参考**：人物和构图照搬，风格由文字决定 | 行内去均值除标准差（保结构，抹掉整体色调统计） |
| `style` | 当**风格参考**：取色调/光线/质地，主体由文字决定 | 收缩到 `mu` / `mu±sigma`（只剩统计特征） |
| `both` | 当**综合参考**：构图、人物、色调、光线全要 | 上面两者各取 50% |

`strength` 默认 `1.0`，此时三档完全等价——指令句之外的差别只在"降 strength 时丢什么"。
