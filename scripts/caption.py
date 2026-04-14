"""
Minimal captioner for Flux face LoRA.

Strategy (known to work well for Flux face LoRAs):
- Use a unique trigger token: "ohwx man"
- Keep captions short, varied by shot type (close-up / portrait / full body),
  based on face size in the cropped image
- Do NOT describe facial features (hair, eyes, etc) — we want the LoRA to
  *be* the subject's features, not bind them to text tokens.
"""

import os, glob, json
import numpy as np, cv2
from insightface.app import FaceAnalysis

TRIGGER = "ohwx man"
PROCESSED_DIR = "/root/avatar/dataset/processed"

def classify_shot(face_frac):
    if face_frac > 0.08:
        return "close-up"
    elif face_frac > 0.02:
        return "portrait"
    else:
        return "full body"

def main():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    files = sorted(glob.glob(f"{PROCESSED_DIR}/*.jpg"))
    print(f"Captioning {len(files)} images")
    for f in files:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        faces = app.get(img)
        if not faces:
            face_frac = 0.0
        else:
            face = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            fw = face.bbox[2]-face.bbox[0]
            fh = face.bbox[3]-face.bbox[1]
            face_frac = (fw*fh)/(w*h)

        shot = classify_shot(face_frac)
        if shot == "close-up":
            cap = f"a close-up photo of {TRIGGER}"
        elif shot == "portrait":
            cap = f"a portrait photo of {TRIGGER}"
        else:
            cap = f"a photo of {TRIGGER}, full body"

        txt_path = f[:-4] + ".txt"
        with open(txt_path, "w") as fp:
            fp.write(cap)
        print(f"  {os.path.basename(f):<10} face_frac={face_frac:.4f}  →  {cap}")

if __name__ == "__main__":
    main()
