"""
Auto-analyze dataset: detect faces, cluster identities, filter bad photos.

For each input image:
  - detect all faces with insightface (buffalo_l)
  - compute 512-d embeddings
  - store bbox, embedding, image size

Then:
  - cluster embeddings across all detections
  - pick the dominant cluster (= "the subject") as the one appearing most often
  - for each image: keep the face belonging to the subject cluster, ignore others
  - reject images where:
      * no face detected
      * subject face is too small (bbox area < min_face_frac of image)
      * subject is not present in the image (no face matches subject cluster)

Writes:
  - analysis.json with per-image decision
  - annotated.jpg contact sheet with bboxes drawn
"""

import os, glob, json, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from insightface.app import FaceAnalysis

MIN_FACE_FRAC = 0.006   # face bbox area must be >= 0.6% of image area (keeps full-body shots)
SUBJECT_SIM_THRESHOLD = 0.35  # cosine similarity vs cluster centroid to be "subject"

def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

def main(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    files = sorted([f for f in glob.glob(os.path.join(input_dir, "*"))
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    print(f"Found {len(files)} images in {input_dir}")

    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    # Step 1: detect all faces
    detections = []  # list of dicts
    for idx, f in enumerate(files, 1):
        img = cv2.imread(f)
        if img is None:
            print(f"[{idx:02d}] {os.path.basename(f)}: UNREADABLE")
            continue
        h, w = img.shape[:2]
        faces = app.get(img)
        area_img = h * w
        face_list = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int).tolist()
            fw, fh = x2 - x1, y2 - y1
            face_list.append({
                "bbox": [x1, y1, x2, y2],
                "area_frac": (fw * fh) / area_img,
                "det_score": float(face.det_score),
                "embedding": face.normed_embedding.tolist(),
            })
        detections.append({
            "file": f,
            "basename": os.path.basename(f),
            "w": w, "h": h,
            "faces": face_list,
        })
        print(f"[{idx:02d}] {os.path.basename(f):<60} {w}x{h} faces={len(face_list)}")

    # Step 2: find the subject identity via majority voting
    # For each image that has exactly one face → strong vote for that embedding
    # We use single-face images to build the subject centroid.
    single_face_embs = [np.array(d["faces"][0]["embedding"]) for d in detections if len(d["faces"]) == 1]
    if not single_face_embs:
        # fallback: use the largest face from each image
        single_face_embs = [np.array(max(d["faces"], key=lambda x: x["area_frac"])["embedding"])
                            for d in detections if d["faces"]]

    embs = np.stack(single_face_embs)
    # iterative centroid refinement: start from mean, keep only those close to it
    centroid = embs.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-8
    for _ in range(3):
        sims = embs @ centroid
        keep = sims > (sims.mean() - 0.1)
        centroid = embs[keep].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8

    # Step 3: for each image, pick the face matching subject
    results = []
    for d in detections:
        decision = {"file": d["file"], "basename": d["basename"],
                    "w": d["w"], "h": d["h"], "status": None,
                    "subject_bbox": None, "subject_sim": None,
                    "area_frac": None, "n_faces": len(d["faces"])}
        if not d["faces"]:
            decision["status"] = "reject_no_face"
            results.append(decision)
            continue
        # find best match to subject centroid
        sims = [cos_sim(np.array(f["embedding"]), centroid) for f in d["faces"]]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        best_face = d["faces"][best_idx]
        decision["subject_sim"] = round(best_sim, 3)
        decision["subject_bbox"] = best_face["bbox"]
        decision["area_frac"] = round(best_face["area_frac"], 4)

        if best_sim < SUBJECT_SIM_THRESHOLD:
            decision["status"] = "reject_not_subject"
        elif best_face["area_frac"] < MIN_FACE_FRAC:
            decision["status"] = "reject_face_too_small"
        else:
            decision["status"] = "accept"
        results.append(decision)

    # Step 4: write report + annotated contact sheet
    accepted = [r for r in results if r["status"] == "accept"]
    print(f"\n=== SUMMARY ===")
    print(f"Total: {len(results)}, Accepted: {len(accepted)}")
    for r in results:
        flag = "✓" if r["status"] == "accept" else "✗"
        print(f"  {flag} {r['basename']:<60} {r['status']:<25} sim={r['subject_sim']} area={r['area_frac']}")

    with open(os.path.join(output_dir, "analysis.json"), "w") as f:
        json.dump({"centroid": centroid.tolist(), "results": results}, f, indent=2)

    # Contact sheet
    cols, thumb = 5, 500
    rows = (len(results) + cols - 1) // cols
    grid = Image.new("RGB", (cols * thumb, rows * thumb), "white")
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    for i, r in enumerate(results):
        img = Image.open(r["file"]).convert("RGB")
        if r["subject_bbox"]:
            d = ImageDraw.Draw(img)
            d.rectangle(r["subject_bbox"], outline="lime" if r["status"] == "accept" else "red", width=8)
        w, h = img.size
        scale = thumb / max(w, h)
        img2 = img.resize((int(w * scale), int(h * scale)))
        x, y = (i % cols) * thumb, (i // cols) * thumb
        grid.paste(img2, (x + (thumb - img2.width) // 2, y + (thumb - img2.height) // 2))
        color = "green" if r["status"] == "accept" else "red"
        draw.rectangle([x, y, x + thumb, y + thumb], outline=color, width=4)
        label = f"{i+1} {r['status']}\nsim={r['subject_sim']} af={r['area_frac']}"
        draw.rectangle([x + 2, y + 2, x + 300, y + 48], fill="white")
        draw.text((x + 6, y + 4), label, fill="black", font=font)
    grid.save(os.path.join(output_dir, "annotated.jpg"), quality=85)
    print(f"\nWrote {output_dir}/analysis.json and {output_dir}/annotated.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/root/avatar/selected")
    ap.add_argument("--output", default="/root/avatar/dataset")
    args = ap.parse_args()
    main(args.input, args.output)
