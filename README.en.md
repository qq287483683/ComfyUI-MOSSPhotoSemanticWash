# PhotoSemanticWash (MOSS portrait edition)

A ComfyUI node that ports the **Krea 2 Moodboard** idea to **MOSS / Qwen-Image 2.1** text
encoders: instead of VAE-encoding the reference, the image goes through the encoder's vision
tower, gets cut into 32×32 vision tokens, and is encoded in the *same sequence* as your prompt.
The prompt carries style and detail; the image carries subject and composition.

- Node: `PhotoSemanticWash (MOSS 人像版)`, class `PhotoSemanticWash`
- Category: `semantic wash`
- Output: a single `CONDITIONING`

## Why not use Krea2's node directly

`moodboard.py` hardcodes four Krea2-only things. Swapping the CLIP fails loudly or, worse,
silently mixes the wrong rows:

| Krea2 original | This node |
|---|---|
| `clip.tokenize(..., llama_template=KREA2_TEMPLATE)` | no template argument; CLIP uses its own |
| `tokens["qwen3vl_4b"]` hardcoded key | take the first valid sequence |
| locate the vision span via `IM_START=151644 / USER=872 / VISION_START=151652` | **grey-image differencing**: encode the same text once with the real image and once with a flat grey image, then take the first row that differs |
| `reshape(b, seq, 12, fused//12)` (Krea2 head packing) | dropped; row-wise `mean / std` instead |

The `strength` semantics are preserved exactly: `1.0` is untouched; lowering it pulls the
vision rows toward `mu` / `mu ± sigma`, i.e. it removes information rather than scaling
magnitudes (per-token RMSNorms would erase scaling anyway).

## Inputs

| Name | Default | Notes |
|---|---|---|
| `clip` | — | MOSS or Qwen-Image 2.1 text encoder (must have a vision tower) |
| `prompt` | — | vision tokens are spliced into this text before encoding |
| `strength` | `1.0` | 1.0 = full reference; lower = same person, cleaner look |
| `vision_px` | `1536` | longest side fed to the vision tower; `0` disables resize; max 4096 |
| `image` | — | reference; leave unconnected for a plain text encode |
| `extract` | `subject` | `subject` keeps subject + composition; `style` keeps palette/light/texture only; `both` keeps both |
| `position` | `before` | vision tokens before or after the prompt; `after` leaks less content |
| `style_directive` | `true` | inject the "use this image as a subject/style guide" sentence |
| `reference_processing` | `full` | `2x2 crops` / `4x4 tiles` cut the image into shuffled tiles — kills composition, intended for texture transfer |

Compared to Krea2 there is no `indirect` (delete vision rows, style-only mode) and no `image2`.

### Which `extract` to pick

| Mode | Directive | Target when `strength` < 1 |
|---|---|---|
| `subject` | subject guide: copy the subject and composition, text owns the style | per-row whitening (keeps structure, drops global tone) |
| `style` | style guide: keep palette/light/texture, text owns the subject | collapse to `mu` / `mu±sigma` |
| `both` | combined guide: keep subject, composition, palette and light | 50/50 of the two above |

At the default `strength = 1.0` all three modes are identical — the difference only shows up
in *what information you give up* when you lower it.

## vision_px matters more than sampler settings

| vision_px | resized | vision tokens |
|---|---|---|
| 384 | 320×448 | 14×10 = 140 |
| 768 | 672×896 | 28×21 = 588 |
| 1024 | 896×1184 | 37×28 = 1036 |
| 1536 | ≈1152×1536 | 48×36 = 1728 |

A pair of knee-high boots occupies only 3–5 cells at 384 and gets swallowed by "legs".
1024+ gives the shaft, the cuff and the suede/patent highlights their own tokens.
**Lost boots / lost accessories is usually a token budget problem, not a sampler problem.**

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/qq287483683/ComfyUI-MOSSPhotoSemanticWash.git
```

Restart ComfyUI, then look under **New Node → semantic wash**.

## Wiring

```
CLIPLoader(MOSS / qwen_image) ──┐
                                 ├─ PhotoSemanticWash ── KSampler(positive)
LoadImage ───────────────────────┘
any prompt box ──────────────────┘
```

Keep `negative` on a normal `CLIPTextEncode`.

## Status

- ✅ Registered, encoded and rendered on ComfyUI 0.43.1 with MOSS Base/SFT (bf16) and Qwen-Image 2.1 encoders
- ✅ Grey-image span location verified on both MOSS (qwen35) and Qwen3-VL tokenizers
- ⚠️ `2x2 crops` / `4x4 tiles` are untested for portraits (default is `full`)
- ⚠️ Single reference only

## License

MIT
