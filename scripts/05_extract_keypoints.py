"""
Extract MediaPipe Holistic keypoints (pose + both hands) for every video of the subset.

Usage (from the signword/ folder, venv active):
    python scripts/05_extract_keypoints.py --limit 10     # quick test
    python scripts/05_extract_keypoints.py                # full run
    python scripts/05_extract_keypoints.py --workers 3    # choose the number of processes

Safe to stop (Ctrl+C) and re-run: finished files are skipped, videos not downloaded yet are
skipped too, so you can run it while the download is still going.

Output:
    data/keypoints/<video id>-<GLOSS>.npy   array (T, 75, 3) float32
        rows 0-32  : pose (33 landmarks)
        rows 33-53 : left hand (21)
        rows 54-74 : right hand (21)
        columns    : x, y (normalized 0-1 by image size), z (relative depth)
        a landmark that was not detected is (0, 0, 0)
    data/keypoints_log.csv   one row per processed video (frames, fps, hand detection rates)
"""
import argparse
import os
import time
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

TABLE = "data/clean/emergency_table.csv"
VIDEO_ROOT = "data/asl_raw"
OUT_DIR = "data/keypoints"
LOG = "data/keypoints_log.csv"

_holistic = None


def _init(complexity):
    """Create one MediaPipe model per worker process."""
    global _holistic
    import mediapipe as mp

    cv2.setNumThreads(1)
    _holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=complexity,
        smooth_landmarks=True,
        refine_face_landmarks=False,
    )


def _pts(landmarks, n):
    if landmarks is None:
        return np.zeros((n, 3), dtype=np.float32), False
    arr = np.array([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)
    return arr, True


def process(job):
    video_path, out_path, key = job
    rec = {"keypoint_file": key, "status": "ok", "n_frames": 0, "fps": 0.0,
           "frac_left": 0.0, "frac_right": 0.0, "frac_any_hand": 0.0, "seconds": 0.0}
    t0 = time.time()
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            rec["status"] = "cannot_open"
            return rec
        rec["fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

        frames, left, right = [], [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = _holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pose, _ = _pts(res.pose_landmarks, 33)
            lh, ok_l = _pts(res.left_hand_landmarks, 21)
            rh, ok_r = _pts(res.right_hand_landmarks, 21)
            frames.append(np.concatenate([pose, lh, rh]))
            left.append(ok_l)
            right.append(ok_r)
        cap.release()

        if not frames:
            rec["status"] = "no_frames"
            return rec

        arr = np.stack(frames).astype(np.float32)
        tmp = out_path[:-4] + ".tmp.npy"          # write then rename: no corrupt files if interrupted
        np.save(tmp, arr)
        os.replace(tmp, out_path)

        left, right = np.array(left), np.array(right)
        rec["n_frames"] = len(frames)
        rec["frac_left"] = float(left.mean())
        rec["frac_right"] = float(right.mean())
        rec["frac_any_hand"] = float((left | right).mean())
        if rec["frac_any_hand"] == 0:
            rec["status"] = "no_hands"
    except Exception as e:  # keep the run going whatever happens to one video
        rec["status"] = f"error: {type(e).__name__}: {e}"[:120]
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process at most N videos (test)")
    ap.add_argument("--workers", type=int, default=max(1, min(4, cpu_count() - 1)))
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe pose model complexity (0 = fastest)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(TABLE)

    jobs, n_existing, n_missing = [], 0, 0
    for r in df.itertuples():
        video = os.path.join(VIDEO_ROOT, r.zip_path)
        out = os.path.join(OUT_DIR, r.keypoint_file)
        if os.path.exists(out):
            n_existing += 1
        elif not os.path.exists(video):
            n_missing += 1
        else:
            jobs.append((video, out, r.keypoint_file))

    print(f"table: {len(df)} videos | already done: {n_existing} | "
          f"not downloaded yet: {n_missing} | to process now: {len(jobs)}")
    if args.limit:
        jobs = jobs[: args.limit]
        print(f"--limit: processing only {len(jobs)}")
    if not jobs:
        print("nothing to do")
        return

    records = []
    t0 = time.time()
    try:
        with Pool(args.workers, initializer=_init, initargs=(args.complexity,)) as pool:
            for rec in tqdm(pool.imap_unordered(process, jobs), total=len(jobs)):
                records.append(rec)
    except KeyboardInterrupt:
        print("\ninterrupted: progress is saved, re-run to continue")
    finally:
        if records:
            new = pd.DataFrame(records)
            if os.path.exists(LOG):
                new = pd.concat([pd.read_csv(LOG), new]).drop_duplicates("keypoint_file", keep="last")
            new.to_csv(LOG, index=False)

    if records:
        rl = pd.DataFrame(records)
        elapsed = time.time() - t0
        print(f"\nprocessed {len(rl)} videos in {elapsed:.0f}s "
              f"({elapsed / len(rl):.1f}s per video with {args.workers} workers)")
        print(rl["status"].value_counts().to_string())
        ok = rl[rl["status"].isin(["ok", "no_hands"])]
        if len(ok):
            print("median frames:", int(ok["n_frames"].median()),
                  "| median fps:", round(ok["fps"].median(), 1))
            print("videos with hands detected in < 30% of frames:",
                  int((ok["frac_any_hand"] < 0.3).sum()))
    print("keypoint files on disk:", len([f for f in os.listdir(OUT_DIR) if f.endswith(".npy")]),
          "/", len(df))


if __name__ == "__main__":
    main()
