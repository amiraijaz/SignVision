"""Collect MediaPipe Holistic keypoint sequences for a new sign.

Captures `--sequences` clips of `--frames` frames each from the webcam and
saves them under `dataset/MP_Data/<action>/<seq>/<frame>.npy`. Press 'q'
during the capture to abort.

Example:
    python scripts/collect_data.py "Good morning" --sequences 40 --frames 40
"""

import argparse
import os
import sys

import cv2
import numpy as np
import mediapipe as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from realtime_inference import mediapipe_detection, extract_keypoints, draw_landmarks  # noqa: E402

mp_holistic = mp.solutions.holistic


def collect(action: str, base: str, sequences: int, frames: int, camera: int):
    out_root = os.path.join(base, action)
    os.makedirs(out_root, exist_ok=True)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"ERROR: cannot open camera {camera}", file=sys.stderr)
        return

    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        for seq in range(sequences):
            seq_dir = os.path.join(out_root, str(seq))
            os.makedirs(seq_dir, exist_ok=True)
            for frame_num in range(frames):
                ret, frame = cap.read()
                if not ret:
                    print("Frame grab failed; aborting.")
                    return
                frame = cv2.resize(frame, (640, 480))
                image, results = mediapipe_detection(frame, holistic)
                draw_landmarks(image, results)

                if frame_num == 0:
                    cv2.putText(image, f'STARTING {action} #{seq}', (60, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
                    cv2.imshow('Collect', image)
                    cv2.waitKey(1500)
                else:
                    cv2.putText(image, f'{action} #{seq}  f={frame_num}', (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.imshow('Collect', image)

                np.save(os.path.join(seq_dir, str(frame_num)), extract_keypoints(results))

                if cv2.waitKey(10) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved {sequences} sequences for '{action}' under {out_root}.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('action', help='Phrase label, e.g. "Good morning"')
    p.add_argument('--base', default='dataset/MP_Data')
    p.add_argument('--sequences', type=int, default=40)
    p.add_argument('--frames', type=int, default=40)
    p.add_argument('--camera', type=int, default=0)
    return p.parse_args()


if __name__ == '__main__':
    a = parse_args()
    collect(a.action, a.base, a.sequences, a.frames, a.camera)
