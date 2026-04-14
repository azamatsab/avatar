"""
Flux generation pipeline: base / +LoRA configs using diffusers.

Generates a fixed grid of (prompt x seed) images for each config, saved under
/root/avatar/gallery/{config_name}/. ArcFace eval is run separately.
"""
import os, argparse, json, gc
import torch
from diffusers import FluxPipeline

MODEL_DIR = "/root/avatar/models/flux1-dev"
LORA_CKPT = "/root/avatar/output/ohwx_flux_lora_v1/ohwx_flux_lora_v1_000001750.safetensors"
OUT_ROOT = "/root/avatar/gallery"

# 9 prompts = 3 scenes x 3 variations. All use trigger word.
PROMPTS = [
    # Scene 1: urban / portrait
    ("studio_portrait",      "a close-up portrait photo of ohwx man, studio lighting, neutral grey background, cinematic"),
    ("tokyo_neon",           "a photo of ohwx man walking in a neon-lit tokyo street at night, rain reflections, cinematic"),
    ("cafe_smile",           "a photo of ohwx man smiling, sitting in a cozy cafe, warm window light"),
    # Scene 2: professional
    ("business_suit",        "a professional headshot photo of ohwx man wearing a dark business suit, office background"),
    ("lab_coat",             "a photo of ohwx man in a white lab coat, holding a tablet, modern research lab background"),
    ("stage_speaker",        "a photo of ohwx man giving a presentation on stage, microphone, blurred audience, dramatic spotlight"),
    # Scene 3: adventure / nature
    ("forest_hike",          "a photo of ohwx man hiking in an autumn forest, wearing an outdoor jacket, golden hour light"),
    ("mountain_winter",      "a photo of ohwx man wearing a winter jacket on a snowy mountain peak, clear blue sky, full body"),
    ("desert_sunset",        "a photo of ohwx man standing in a desert at sunset, sand dunes background, warm rim light"),
]

def load_pipeline(lora_path=None):
    print(f"Loading Flux from {MODEL_DIR}")
    pipe = FluxPipeline.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    if lora_path:
        print(f"Loading LoRA from {lora_path}")
        pipe.load_lora_weights(lora_path)
    return pipe

def generate(pipe, config_name, seed=42):
    out_dir = os.path.join(OUT_ROOT, config_name)
    os.makedirs(out_dir, exist_ok=True)
    meta = []
    for idx, (tag, prompt) in enumerate(PROMPTS):
        print(f"  [{idx+1}/{len(PROMPTS)}] {tag}: {prompt[:60]}...")
        gen = torch.Generator("cuda").manual_seed(seed + idx)
        img = pipe(
            prompt=prompt,
            num_inference_steps=25,
            guidance_scale=3.5,
            height=1024, width=1024,
            generator=gen,
        ).images[0]
        fname = f"{idx:02d}_{tag}.jpg"
        img.save(os.path.join(out_dir, fname), quality=92)
        meta.append({"idx": idx, "tag": tag, "prompt": prompt, "seed": seed + idx, "file": fname})
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {len(PROMPTS)} images to {out_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["base", "lora"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.config == "base":
        pipe = load_pipeline(lora_path=None)
        generate(pipe, "01_base", seed=args.seed)
    elif args.config == "lora":
        pipe = load_pipeline(lora_path=LORA_CKPT)
        generate(pipe, "02_lora", seed=args.seed)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
