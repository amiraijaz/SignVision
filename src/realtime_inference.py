"""Real-time Urdu sign-language inference.

Reads webcam frames, extracts MediaPipe Holistic keypoints, classifies
sliding 40-frame windows with the CNN-LSTM, smooths predictions, and
saves the joined Urdu translation as a single MP3.

Run:
    python src/realtime_inference.py
    python src/realtime_inference.py --model models/sign_model_v3.h5 --camera 0
"""

import argparse
import os
import sys
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from gtts import gTTS

from translations import translate_sentence

mp_holistic = mp.solutions.holistic

ACTIONS = [
    'Good morning', 'How are you', 'I am fine', 'Thank you',
    'What is your name', 'Nice to meet you', 'Can you help me', 'Listen to me',
]

SEQUENCE_LENGTH = 40
PREDICT_EVERY_N_FRAMES = 5

PREDICTION_THRESHOLD = 0.65
CONFIDENCE_THRESHOLD = 0.8
MIN_CONSECUTIVE_FRAMES = 15
PREDICTION_COOLDOWN = 1.5
MAX_PREDICTION_TIME = 3.0


class PredictionSmoother:
    def __init__(self, actions, window_size=30):
        self.actions = actions
        self.window_size = window_size
        self.prediction_counts = {a: 0 for a in actions}
        self.current_window = deque(maxlen=window_size)
        self.last_prediction = None
        self.last_prediction_time = time.time()
        self.current_sequence_start = time.time()

    def update(self, prediction, confidence):
        now = time.time()
        if now - self.current_sequence_start > MAX_PREDICTION_TIME:
            self.reset()
            self.current_sequence_start = now

        if confidence > PREDICTION_THRESHOLD:
            self.current_window.append(prediction)

        if len(self.current_window) >= MIN_CONSECUTIVE_FRAMES:
            counts = {}
            for p in self.current_window:
                counts[p] = counts.get(p, 0) + 1
            top, top_count = max(counts.items(), key=lambda x: x[1])
            top_share = top_count / len(self.current_window)
            if top_share > CONFIDENCE_THRESHOLD and now - self.last_prediction_time > PREDICTION_COOLDOWN:
                self.last_prediction = top
                self.last_prediction_time = now
                self.prediction_counts[top] += 1
                self.reset()
                return top
        return None

    def reset(self):
        self.current_window.clear()
        self.current_sequence_start = time.time()


def mediapipe_detection(image, holistic):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = holistic.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def extract_keypoints(results):
    pose = np.array([[r.x, r.y, r.z, r.visibility] for r in results.pose_landmarks.landmark]).flatten() \
        if results.pose_landmarks else np.zeros(33 * 4)
    face = np.array([[r.x, r.y, r.z] for r in results.face_landmarks.landmark]).flatten() \
        if results.face_landmarks else np.zeros(468 * 3)
    lh = np.array([[r.x, r.y, r.z] for r in results.left_hand_landmarks.landmark]).flatten() \
        if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[r.x, r.y, r.z] for r in results.right_hand_landmarks.landmark]).flatten() \
        if results.right_hand_landmarks else np.zeros(21 * 3)
    return np.concatenate([pose, face, lh, rh])


def draw_landmarks(image, results):
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing.draw_landmarks(
        image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
        mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
        mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1))
    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2))
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))


class SignPredictor:
    def __init__(self, model_path='models/sign_model_v3.h5', audio_dir='predicted_audio', camera_index=0):
        self.model = tf.keras.models.load_model(model_path)
        self.camera_index = camera_index
        self.sequence = []
        self.predictions = []
        self.current_sentence = []
        self.smoother = PredictionSmoother(ACTIONS)
        self.audio_dir = audio_dir
        os.makedirs(self.audio_dir, exist_ok=True)

    def create_audio(self):
        if not self.predictions:
            print("No predictions to process.")
            return None

        urdu_text = translate_sentence(self.predictions)
        english = ' '.join(self.predictions)
        print(f"\nFinal Translation:\n  English: {english}\n  Urdu:    {urdu_text}")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(self.audio_dir, f'combined_predictions_{ts}.mp3')
        try:
            gTTS(text=urdu_text, lang='ur').save(out_path)
            print(f"Saved audio: {out_path}")
            return out_path
        except Exception as e:
            print(f"Audio generation failed (likely no internet): {e}")
            return None

    def run(self):
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print(f"ERROR: cannot open camera index {self.camera_index}. "
                  "Plug in a webcam or try --camera 1.", file=sys.stderr)
            return None

        frame_idx = 0
        try:
            with mp_holistic.Holistic(min_detection_confidence=0.5,
                                      min_tracking_confidence=0.5) as holistic:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        print("Failed to read frame; stopping.")
                        break

                    frame = cv2.resize(frame, (640, 480))
                    image, results = mediapipe_detection(frame, holistic)
                    draw_landmarks(image, results)

                    self.sequence.append(extract_keypoints(results))
                    self.sequence = self.sequence[-SEQUENCE_LENGTH:]

                    if len(self.sequence) == SEQUENCE_LENGTH and frame_idx % PREDICT_EVERY_N_FRAMES == 0:
                        res = self.model.predict(np.expand_dims(self.sequence, axis=0), verbose=0)[0]
                        idx = int(np.argmax(res))
                        confidence = float(res[idx])
                        smoothed = self.smoother.update(ACTIONS[idx], confidence)
                        if smoothed and (not self.current_sentence or smoothed != self.current_sentence[-1]):
                            self.current_sentence.append(smoothed)
                            if smoothed not in self.predictions:
                                self.predictions.append(smoothed)
                                print(f"Detected: {smoothed}")

                    cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
                    cv2.putText(image, ' | '.join(self.current_sentence[-5:]), (3, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow('SignVision', image)

                    frame_idx += 1
                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        break
        finally:
            cap.release()
            cv2.destroyAllWindows()

        print("\nPredicted phrases:", self.predictions)
        return self.create_audio()


def parse_args():
    p = argparse.ArgumentParser(description="SignVision real-time inference")
    p.add_argument('--model', default='models/sign_model_v3.h5', help='Path to .h5 model')
    p.add_argument('--audio-dir', default='predicted_audio', help='Directory for output MP3s')
    p.add_argument('--camera', type=int, default=0, help='Webcam index')
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    SignPredictor(model_path=args.model,
                  audio_dir=args.audio_dir,
                  camera_index=args.camera).run()
