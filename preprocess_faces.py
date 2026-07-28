
import os
from multiprocessing import Pool, cpu_count

import cv2
from tqdm import tqdm

SOURCE_ROOT = "data/real_vs_fake/real-vs-fake"
OUTPUT_ROOT = "data/real_vs_fake_cropped/real-vs-fake"
SPLITS = ["train", "valid", "test"]
MARGIN = 0.35  # extra padding around the detected face box, as a fraction of face size
                # (0 = tight crop to just the face; too tight can cut off chin/forehead,
                # so a bit of margin keeps the whole face plus a little context)

# Haar cascade ships with opencv-python — no download needed, works offline.
_face_cascade = None


def get_cascade():
    global _face_cascade
    if _face_cascade is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(cascade_path)
    return _face_cascade


def crop_face(image_path, out_path):
    img = cv2.imread(image_path)
    if img is None:
        return False  # unreadable file, skip

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = get_cascade()
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    h, w = img.shape[:2]

    if len(faces) == 0:
        # No face detected — fall back to using the full original image rather than
        # dropping it, so the dataset size doesn't shrink. Logged so you can see how
        # often this happens.
        cropped = img
    else:
        # If multiple faces detected, take the largest box (most likely the main subject)
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        mx, my = int(fw * MARGIN), int(fh * MARGIN)
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(w, x + fw + mx), min(h, y + fh + my)
        cropped = img[y0:y1, x0:x1]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, cropped)
    return len(faces) > 0


def _process_one(args):
    src_path, dst_path = args
    return crop_face(src_path, dst_path)


def collect_jobs():
    jobs = []
    for split in SPLITS:
        for cls in ["real", "fake"]:
            src_dir = os.path.join(SOURCE_ROOT, split, cls)
            if not os.path.isdir(src_dir):
                print(f"Warning: {src_dir} not found, skipping")
                continue
            for fname in os.listdir(src_dir):
                src_path = os.path.join(src_dir, fname)
                dst_path = os.path.join(OUTPUT_ROOT, split, cls, fname)
                jobs.append((src_path, dst_path))
    return jobs


def main():
    jobs = collect_jobs()
    print(f"Found {len(jobs)} images to process across {SPLITS}")
    print(f"Output will be written to: {OUTPUT_ROOT}\n")

    workers = max(1, cpu_count() - 1)
    faces_found = 0

    with Pool(workers) as pool:
        for found in tqdm(pool.imap(_process_one, jobs, chunksize=64), total=len(jobs)):
            faces_found += int(found)

    no_face_count = len(jobs) - faces_found
    print(f"\nDone. Face detected in {faces_found}/{len(jobs)} images.")
    print(f"{no_face_count} images had no face detected — used full original image as fallback.")
    if len(jobs) > 0 and no_face_count / len(jobs) > 0.15:
        print("Note: that's a fairly high fallback rate. If it seems too high, the Haar "
              "cascade may be missing faces at odd angles/lighting — worth a quick look "
              "at a few of the fallback cases before trusting the crop fully.")


if __name__ == "__main__":
    main()