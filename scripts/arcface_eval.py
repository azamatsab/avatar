"""
Compute ArcFace identity similarity between reference dataset and generated images.

Usage:
  python arcface_eval.py --ref /root/avatar/dataset/processed --gen /root/avatar/gallery/run_name

Outputs:
  results.csv — per-image similarity + shot stats
  Prints mean/median/std cosine similarity.

The reference embedding is the mean of all face embeddings from the reference dir,
normalized. For each generated image we pick the largest face and compute cosine
similarity vs the reference centroid.
"""

import os, glob, argparse, csv, warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from insightface.app import FaceAnalysis

def get_app():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app

def get_face_embedding(app, img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    faces = app.get(img)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
    return face.normed_embedding

def main(ref_dir, gen_dir, out_csv):
    app = get_app()
    # reference centroid
    ref_files = sorted(glob.glob(os.path.join(ref_dir, "*.jpg")) +
                       glob.glob(os.path.join(ref_dir, "*.jpeg")) +
                       glob.glob(os.path.join(ref_dir, "*.png")))
    ref_embs = []
    for f in ref_files:
        emb = get_face_embedding(app, f)
        if emb is not None:
            ref_embs.append(emb)
    if not ref_embs:
        print(f"No faces in reference {ref_dir}")
        return
    centroid = np.mean(ref_embs, axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-8
    print(f"Reference: {len(ref_embs)} faces from {len(ref_files)} images")

    # generated
    gen_files = sorted(glob.glob(os.path.join(gen_dir, "*.jpg")) +
                       glob.glob(os.path.join(gen_dir, "*.jpeg")) +
                       glob.glob(os.path.join(gen_dir, "*.png")))
    print(f"Evaluating {len(gen_files)} generated images")

    rows = []
    sims = []
    no_face = 0
    for f in gen_files:
        emb = get_face_embedding(app, f)
        if emb is None:
            rows.append({"file": os.path.basename(f), "sim": None, "note": "no_face"})
            no_face += 1
            continue
        sim = float(np.dot(emb, centroid))
        sims.append(sim)
        rows.append({"file": os.path.basename(f), "sim": round(sim, 4), "note": ""})

    sims_arr = np.array(sims)
    print(f"\n=== RESULTS ({gen_dir}) ===")
    print(f"Images with detected face: {len(sims)}/{len(gen_files)}")
    print(f"ArcFace cosine similarity vs reference centroid:")
    if len(sims) > 0:
        print(f"  mean:   {sims_arr.mean():.4f}")
        print(f"  median: {np.median(sims_arr):.4f}")
        print(f"  std:    {sims_arr.std():.4f}")
        print(f"  min:    {sims_arr.min():.4f}")
        print(f"  max:    {sims_arr.max():.4f}")
    print(f"No-face rate: {no_face/max(1,len(gen_files)):.1%}")

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "sim", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Reference dataset dir")
    ap.add_argument("--gen", required=True, help="Generated images dir")
    ap.add_argument("--out", default="eval_results.csv")
    args = ap.parse_args()
    main(args.ref, args.gen, args.out)
