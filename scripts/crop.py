"""
Face-aware cropping using analysis.json.

For each accepted image:
  - find subject bbox + other faces
  - compute the largest rectangle that:
      * contains the subject face with ≥20% padding
      * excludes all other detected faces
      * stays inside image bounds
  - write cropped image to output dir with zero-padded index

If crop result has short side < 1024, we upscale 2x with Lanczos
(rare — only for already-small inputs like 960x1280). Flag in log.
"""

import os, json, argparse, shutil
from PIL import Image

def compute_crop(subj_bbox, other_bboxes, w, h, pad_frac=0.35):
    """
    Return (x1,y1,x2,y2) crop that:
    - contains subject bbox + pad
    - excludes all other_bboxes
    - maximizes area
    """
    sx1, sy1, sx2, sy2 = subj_bbox
    fw, fh = sx2 - sx1, sy2 - sy1
    # expand by pad_frac of face size on all sides
    exp = int(max(fw, fh) * pad_frac)
    cx1, cy1 = max(0, sx1 - exp), max(0, sy1 - exp)
    cx2, cy2 = min(w, sx2 + exp), min(h, sy2 + exp)

    # try to grow: expand to image bounds unless a non-subject face blocks us
    # directions: left, right, up, down
    def face_in_box(x1,y1,x2,y2, ob):
        ox1,oy1,ox2,oy2 = ob
        # any overlap?
        return not (ox2 < x1 or ox1 > x2 or oy2 < y1 or oy1 > y2)

    # grow left
    while cx1 > 0:
        new = cx1 - 1
        if any(face_in_box(new, cy1, cx2, cy2, ob) for ob in other_bboxes):
            break
        cx1 = new
    # grow right
    while cx2 < w:
        new = cx2 + 1
        if any(face_in_box(cx1, cy1, new, cy2, ob) for ob in other_bboxes):
            break
        cx2 = new
    # grow up
    while cy1 > 0:
        new = cy1 - 1
        if any(face_in_box(cx1, new, cx2, cy2, ob) for ob in other_bboxes):
            break
        cy1 = new
    # grow down
    while cy2 < h:
        new = cy2 + 1
        if any(face_in_box(cx1, cy1, cx2, new, ob) for ob in other_bboxes):
            break
        cy2 = new

    return cx1, cy1, cx2, cy2

def main(analysis_path, output_dir, target_short_side=1024):
    os.makedirs(output_dir, exist_ok=True)
    with open(analysis_path) as f:
        data = json.load(f)
    results = data["results"]

    # build map: file -> all face bboxes (we need "other_bboxes" which weren't stored)
    # The analysis.json only has subject_bbox. We need to re-read or re-detect other faces.
    # Simpler: re-load per image from the analysis stored data. But we only stored subject.
    # → We'll re-detect on the fly but using cached embeddings would be nicer. For 21 imgs, re-detect is ok.
    # Actually — the crop ignores other faces by re-detecting via embeddings comparison.
    # Simpler: re-run face detection here for each accepted image, skip faces close to subject centroid.

    import numpy as np
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    centroid = np.array(data["centroid"])

    accepted = [r for r in results if r["status"] == "accept"]
    print(f"Processing {len(accepted)} accepted images → {output_dir}")
    log = []
    for idx, r in enumerate(accepted, 1):
        import cv2
        img_cv = cv2.imread(r["file"])
        h, w = img_cv.shape[:2]
        faces = app.get(img_cv)
        subj_bbox = None
        other_bboxes = []
        best_sim = -1
        for face in faces:
            emb = face.normed_embedding
            sim = float(np.dot(emb, centroid) / (np.linalg.norm(emb) * np.linalg.norm(centroid) + 1e-8))
            bbox = face.bbox.astype(int).tolist()
            if sim > best_sim:
                if subj_bbox is not None:
                    other_bboxes.append(subj_bbox)
                subj_bbox = bbox
                best_sim = sim
            else:
                other_bboxes.append(bbox)

        x1,y1,x2,y2 = compute_crop(subj_bbox, other_bboxes, w, h, pad_frac=0.5)
        img = Image.open(r["file"]).convert("RGB")
        crop = img.crop((x1,y1,x2,y2))
        cw, ch = crop.size

        # upscale if too small
        upscaled = False
        short = min(cw, ch)
        if short < target_short_side:
            scale = target_short_side / short
            new_size = (int(cw * scale), int(ch * scale))
            crop = crop.resize(new_size, Image.LANCZOS)
            upscaled = True

        out_name = f"{idx:02d}.jpg"
        out_path = os.path.join(output_dir, out_name)
        crop.save(out_path, quality=95)
        log.append({
            "idx": idx, "src": r["basename"], "out": out_name,
            "src_size": [w, h], "crop_box": [x1,y1,x2,y2],
            "crop_size": [cw, ch], "final_size": list(crop.size),
            "upscaled": upscaled, "n_other_faces": len(other_bboxes),
        })
        print(f"  {idx:02d}: {r['basename'][:45]:<45} {w}x{h} → crop {cw}x{ch}{'  ↑upscaled' if upscaled else ''}{'  ('+str(len(other_bboxes))+' others excluded)' if other_bboxes else ''}")

    with open(os.path.join(output_dir, "crop_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nDone. {len(log)} crops in {output_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="/root/avatar/dataset/analysis.json")
    ap.add_argument("--output", default="/root/avatar/dataset/processed")
    args = ap.parse_args()
    main(args.analysis, args.output)
