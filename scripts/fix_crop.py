"""
Smarter face-aware crop that correctly excludes non-subject faces.

Strategy: for each image, detect all faces. The subject is picked by similarity
to the centroid (from analysis.json). For each OTHER face, we figure out which
side of the subject it's on and constrain the crop to exclude it entirely.

This avoids the bug where initial subject+padding overlaps another face but
the grow-only logic doesn't shrink to fix it.
"""

import os, glob, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from PIL import Image
from insightface.app import FaceAnalysis

TARGET_SHORT = 1024
PAD_FRAC = 0.45

def subject_crop(img_shape, subj, others):
    """
    img_shape: (h, w)
    subj: (x1,y1,x2,y2)
    others: list of (x1,y1,x2,y2)
    Returns (x1,y1,x2,y2) crop that:
      - contains subj with padding,
      - excludes every face in others,
      - is as large as possible.
    """
    h, w = img_shape
    sx1, sy1, sx2, sy2 = subj
    scx, scy = (sx1 + sx2) / 2, (sy1 + sy2) / 2

    # start with full image bounds
    cx1, cy1, cx2, cy2 = 0, 0, w, h

    # For each other face: push the nearest edge inward to exclude it.
    for ox1, oy1, ox2, oy2 in others:
        ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
        # dx, dy = offset from subject center
        dx = ocx - scx
        dy = ocy - scy
        # Choose the axis where the OTHER face is further from subject.
        # That's the cleaner cut.
        # We want to move ONE edge so that the other face is outside.
        horizontally_separable = abs(dx) > (sx2 - sx1) * 0.3 or ox1 > sx2 or ox2 < sx1
        vertically_separable = abs(dy) > (sy2 - sy1) * 0.3 or oy1 > sy2 or oy2 < sy1

        # If both work, pick the one that saves more pixels (bigger resulting area).
        candidates = []
        if horizontally_separable:
            if dx > 0:  # other is to the right
                new_cx2 = min(cx2, ox1 - 1)
                if new_cx2 > sx2:
                    area = (new_cx2 - cx1) * (cy2 - cy1)
                    candidates.append(("right", new_cx2, area))
            else:  # other is to the left
                new_cx1 = max(cx1, ox2 + 1)
                if new_cx1 < sx1:
                    area = (cx2 - new_cx1) * (cy2 - cy1)
                    candidates.append(("left", new_cx1, area))
        if vertically_separable:
            if dy > 0:  # other is below
                new_cy2 = min(cy2, oy1 - 1)
                if new_cy2 > sy2:
                    area = (cx2 - cx1) * (new_cy2 - cy1)
                    candidates.append(("bottom", new_cy2, area))
            else:  # other is above
                new_cy1 = max(cy1, oy2 + 1)
                if new_cy1 < sy1:
                    area = (cx2 - cx1) * (cy2 - new_cy1)
                    candidates.append(("top", new_cy1, area))

        if not candidates:
            # fallback: drastically shrink around the subject face
            pad = int(max(sx2 - sx1, sy2 - sy1) * 0.25)
            cx1 = max(cx1, int(sx1 - pad))
            cy1 = max(cy1, int(sy1 - pad))
            cx2 = min(cx2, int(sx2 + pad))
            cy2 = min(cy2, int(sy2 + pad))
            continue

        # pick the candidate with the largest remaining area
        candidates.sort(key=lambda c: -c[2])
        side, val, _ = candidates[0]
        if side == "right":
            cx2 = int(val)
        elif side == "left":
            cx1 = int(val)
        elif side == "bottom":
            cy2 = int(val)
        elif side == "top":
            cy1 = int(val)

    # Ensure subject still has some padding around it.
    pad = int(max(sx2 - sx1, sy2 - sy1) * PAD_FRAC)
    cx1 = max(0, min(cx1, sx1 - pad))
    cy1 = max(0, min(cy1, sy1 - pad))
    cx2 = min(w, max(cx2, sx2 + pad))
    cy2 = min(h, max(cy2, sy2 + pad))

    # clamp within image
    cx1 = max(0, cx1); cy1 = max(0, cy1)
    cx2 = min(w, cx2); cy2 = min(h, cy2)
    return int(cx1), int(cy1), int(cx2), int(cy2)


def main():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    with open("/root/avatar/dataset/analysis.json") as f:
        data = json.load(f)
    centroid = np.array(data["centroid"])

    # We work from the ORIGINAL source images, not the previously cropped ones
    # because the bad crops already had other faces baked in.
    accepted = [r for r in data["results"] if r["status"] == "accept"]
    os.makedirs("/root/avatar/dataset/processed", exist_ok=True)

    print(f"Re-cropping {len(accepted)} images from originals")
    for idx, r in enumerate(accepted, 1):
        src = r["file"]
        img_cv = cv2.imread(src)
        h, w = img_cv.shape[:2]
        faces = app.get(img_cv)
        if not faces:
            print(f"  {idx:02d}: {r['basename']} — NO FACE, skip")
            continue

        # pick subject as best match to centroid
        best = None; best_sim = -1
        others_bbox = []
        for face in faces:
            sim = float(np.dot(face.normed_embedding, centroid) /
                        (np.linalg.norm(face.normed_embedding) * np.linalg.norm(centroid) + 1e-8))
            if sim > best_sim:
                if best is not None:
                    others_bbox.append(tuple(best["bbox"]))
                best = {"bbox": face.bbox.astype(int).tolist(), "sim": sim}
                best_sim = sim
            else:
                others_bbox.append(tuple(face.bbox.astype(int).tolist()))

        subj = tuple(best["bbox"])
        x1, y1, x2, y2 = subject_crop((h, w), subj, others_bbox)

        # clamp extreme aspect
        cw, ch = x2 - x1, y2 - y1
        ar = cw / ch if ch else 1
        if ar < 0.5:
            # too tall: shrink height around subject center
            scy = (subj[1] + subj[3]) / 2
            new_h = int(cw / 0.5)
            ny1 = max(0, int(scy - new_h / 2))
            ny2 = min(h, ny1 + new_h)
            ny1 = max(0, ny2 - new_h)
            y1, y2 = ny1, ny2
        elif ar > 2.0:
            scx = (subj[0] + subj[2]) / 2
            new_w = int(ch * 2.0)
            nx1 = max(0, int(scx - new_w / 2))
            nx2 = min(w, nx1 + new_w)
            nx1 = max(0, nx2 - new_w)
            x1, x2 = nx1, nx2

        img = Image.open(src).convert("RGB")
        crop = img.crop((x1, y1, x2, y2))
        cw2, ch2 = crop.size
        upscaled = False
        if min(cw2, ch2) < TARGET_SHORT:
            scale = TARGET_SHORT / min(cw2, ch2)
            crop = crop.resize((int(cw2 * scale), int(ch2 * scale)), Image.LANCZOS)
            upscaled = True

        out = f"/root/avatar/dataset/processed/{idx:02d}.jpg"
        crop.save(out, quality=95)
        tag = f"↑upscaled" if upscaled else ""
        ot = f"({len(others_bbox)} others excluded)" if others_bbox else ""
        print(f"  {idx:02d}: {r['basename'][:45]:<45} {w}x{h} → {crop.size[0]}x{crop.size[1]} {tag} {ot}")

if __name__ == "__main__":
    main()
