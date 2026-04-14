"""
Drive ComfyUI via HTTP API to generate images with LoRA + PuLID (+ optional ControlNet).

Usage:
  python comfy_generate.py --config pulid --out /root/avatar/gallery/03_pulid
  python comfy_generate.py --config full  --out /root/avatar/gallery/04_full
"""
import os, sys, json, time, argparse, uuid, urllib.request, urllib.parse
from PIL import Image
import io

COMFY_HOST = "127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())

PROMPTS = [
    ("studio_portrait",  "a close-up portrait photo of ohwx man, studio lighting, neutral grey background, cinematic"),
    ("tokyo_neon",       "a photo of ohwx man walking in a neon-lit tokyo street at night, rain reflections, cinematic"),
    ("cafe_smile",       "a photo of ohwx man smiling, sitting in a cozy cafe, warm window light"),
    ("business_suit",    "a professional headshot photo of ohwx man wearing a dark business suit, office background"),
    ("lab_coat",         "a photo of ohwx man in a white lab coat, holding a tablet, modern research lab background"),
    ("stage_speaker",    "a photo of ohwx man giving a presentation on stage, microphone, blurred audience, dramatic spotlight"),
    ("forest_hike",      "a photo of ohwx man hiking in an autumn forest, wearing an outdoor jacket, golden hour light"),
    ("mountain_winter",  "a photo of ohwx man wearing a winter jacket on a snowy mountain peak, clear blue sky, full body"),
    ("desert_sunset",    "a photo of ohwx man standing in a desert at sunset, sand dunes background, warm rim light"),
]


def build_workflow(prompt_text, seed, use_lora=True, use_pulid=True, use_controlnet=False,
                   ref_image="ref_face.jpg", pose_image="pose_ref.png"):
    """Build ComfyUI API-format workflow."""
    wf = {}

    # Core model loaders
    wf["1"]  = {"class_type": "UNETLoader",     "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"}}
    wf["2"]  = {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "t5xxl_fp16.safetensors", "clip_name2": "clip_l.safetensors", "type": "flux"}}
    wf["3"]  = {"class_type": "VAELoader",      "inputs": {"vae_name": "ae.safetensors"}}

    model_ref = ["1", 0]
    clip_ref = ["2", 0]

    # Optional LoRA
    if use_lora:
        wf["4"] = {"class_type": "LoraLoader", "inputs": {
            "model": model_ref,
            "clip": clip_ref,
            "lora_name": "ohwx_flux_lora_1750.safetensors",
            "strength_model": 1.0,
            "strength_clip": 1.0,
        }}
        model_ref = ["4", 0]
        clip_ref = ["4", 1]

    # Optional PuLID
    if use_pulid:
        wf["10"] = {"class_type": "LoadImage",                 "inputs": {"image": ref_image, "upload": "image"}}
        wf["11"] = {"class_type": "PulidFluxInsightFaceLoader","inputs": {"provider": "CPU"}}
        wf["12"] = {"class_type": "PulidFluxEvaClipLoader",    "inputs": {}}
        wf["13"] = {"class_type": "PulidFluxModelLoader",      "inputs": {"pulid_file": "pulid_flux_v0.9.1.safetensors"}}
        wf["14"] = {"class_type": "ApplyPulidFlux", "inputs": {
            "model":         model_ref,
            "pulid_flux":    ["13", 0],
            "eva_clip":      ["12", 0],
            "face_analysis": ["11", 0],
            "image":         ["10", 0],
            "weight":        0.4,
            "start_at":      0.15,
            "end_at":        0.9,
        }}
        model_ref = ["14", 0]

    # Prompt encoding + guidance
    wf["20"] = {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_text, "clip": clip_ref}}
    wf["21"] = {"class_type": "FluxGuidance",   "inputs": {"conditioning": ["20", 0], "guidance": 3.5}}

    pos_cond = ["21", 0]
    neg_cond = None
    if use_controlnet:
        # Empty negative (Flux doesn't really use neg but ControlNetApplyAdvanced wants it)
        wf["22"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": clip_ref}}
        wf["50"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": "flux_union_pro.safetensors"}}
        wf["51"] = {"class_type": "SetUnionControlNetType", "inputs": {"control_net": ["50", 0], "type": "openpose"}}
        wf["52"] = {"class_type": "LoadImage", "inputs": {"image": pose_image, "upload": "image"}}
        wf["53"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": ["21", 0],
            "negative": ["22", 0],
            "control_net": ["51", 0],
            "image": ["52", 0],
            "vae": ["3", 0],
            "strength": 0.85,
            "start_percent": 0.0,
            "end_percent": 0.8,
        }}
        pos_cond = ["53", 0]
        neg_cond = ["53", 1]

    # Sampling chain — portrait aspect for CN (matches pose canvas), square otherwise
    if use_controlnet:
        lat_w, lat_h = 896, 1216
    else:
        lat_w, lat_h = 1024, 1024
    wf["30"] = {"class_type": "EmptySD3LatentImage", "inputs": {"width": lat_w, "height": lat_h, "batch_size": 1}}
    wf["31"] = {"class_type": "RandomNoise",         "inputs": {"noise_seed": seed}}
    wf["32"] = {"class_type": "KSamplerSelect",      "inputs": {"sampler_name": "euler"}}
    wf["33"] = {"class_type": "BasicScheduler",      "inputs": {"model": model_ref, "scheduler": "simple", "steps": 25, "denoise": 1.0}}
    wf["34"] = {"class_type": "BasicGuider",         "inputs": {"model": model_ref, "conditioning": pos_cond}}
    wf["35"] = {"class_type": "SamplerCustomAdvanced","inputs": {
        "noise":        ["31", 0],
        "guider":       ["34", 0],
        "sampler":      ["32", 0],
        "sigmas":       ["33", 0],
        "latent_image": ["30", 0],
    }}

    # Decode + save
    wf["40"] = {"class_type": "VAEDecode", "inputs": {"samples": ["35", 0], "vae": ["3", 0]}}
    wf["41"] = {"class_type": "SaveImage", "inputs": {"images": ["40", 0], "filename_prefix": "comfy_out"}}

    return wf


def queue_workflow(workflow):
    data = json.dumps({"prompt": workflow, "client_id": CLIENT_ID}).encode()
    req = urllib.request.Request(f"http://{COMFY_HOST}/prompt", data=data,
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read())


def get_history(prompt_id):
    req = urllib.request.Request(f"http://{COMFY_HOST}/history/{prompt_id}")
    resp = urllib.request.urlopen(req)
    return json.loads(resp.read())


def fetch_image(filename, subfolder, type_):
    params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": type_})
    req = urllib.request.Request(f"http://{COMFY_HOST}/view?{params}")
    return urllib.request.urlopen(req).read()


def wait_for_completion(prompt_id, timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        hist = get_history(prompt_id)
        if prompt_id in hist:
            return hist[prompt_id]
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for prompt {prompt_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["pulid", "full", "lora_only", "base_only"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    use_lora  = args.config in ("pulid", "full", "lora_only")
    use_pulid = args.config in ("pulid", "full")

    # For "full" config: only full-body prompts get CN; rest reuse PuLID gallery
    FULL_BODY_IDX = {6, 7, 8}  # forest_hike, mountain_winter, desert_sunset
    PULID_GALLERY = "/root/avatar/gallery/03_lora_pulid"

    os.makedirs(args.out, exist_ok=True)
    meta = []
    for idx, (tag, prompt) in enumerate(PROMPTS):
        # In "full" mode, for non-full-body prompts just copy from PuLID gallery
        if args.config == "full" and idx not in FULL_BODY_IDX:
            src = os.path.join(PULID_GALLERY, f"{idx:02d}_{tag}.jpg")
            dst_name = f"{idx:02d}_{tag}.jpg"
            if os.path.exists(src):
                import shutil
                shutil.copy(src, os.path.join(args.out, dst_name))
                meta.append({"idx": idx, "tag": tag, "prompt": prompt, "seed": args.seed+idx,
                             "file": dst_name, "source": "copied from pulid gallery (CN not applicable)"})
                print(f"[{idx+1}/{len(PROMPTS)}] {tag}: copied from pulid (no CN)", flush=True)
                continue

        use_cn = (args.config == "full" and idx in FULL_BODY_IDX)
        use_controlnet = use_cn
        print(f"[{idx+1}/{len(PROMPTS)}] {tag}: {prompt[:60]}...", flush=True)
        seed = args.seed + idx
        wf = build_workflow(prompt, seed, use_lora=use_lora, use_pulid=use_pulid, use_controlnet=use_controlnet)
        result = queue_workflow(wf)
        prompt_id = result["prompt_id"]
        t0 = time.time()
        hist = wait_for_completion(prompt_id)
        dt = time.time() - t0
        # find output images
        outputs = hist.get("outputs", {})
        saved = False
        for node_id, node_out in outputs.items():
            if "images" in node_out:
                for im in node_out["images"]:
                    if im.get("type") == "output":
                        data = fetch_image(im["filename"], im.get("subfolder", ""), im["type"])
                        img = Image.open(io.BytesIO(data))
                        fname = f"{idx:02d}_{tag}.jpg"
                        img.convert("RGB").save(os.path.join(args.out, fname), quality=92)
                        meta.append({"idx": idx, "tag": tag, "prompt": prompt, "seed": seed, "file": fname, "gen_seconds": round(dt, 1)})
                        print(f"    saved {fname} in {dt:.1f}s", flush=True)
                        saved = True
                        break
                if saved: break
        if not saved:
            print(f"    ! no output for {tag}", flush=True)

    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Done: {len(meta)} images → {args.out}")

if __name__ == "__main__":
    main()
