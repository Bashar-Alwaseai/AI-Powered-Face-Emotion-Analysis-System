import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model, load_model
import os
import logging

logging.basicConfig(level=logging.INFO)

class FaceDetector:
    def __init__(self):
        print("🔄 تحميل YOLO...")
        self.model = YOLO('yolov8n.pt')
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5)

    def detect_faces(self, frame):
        """كشف الوجوه بـ MediaPipe (أسرع وأدق)"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)

        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)
                faces.append({
                    'bbox': [max(0, x1), max(0, y1), min(w, x2), min(h, y2)],
                    'confidence': float(detection.score[0])
                })
        return faces

class EmotionDetector:
    EMOTIONS = ['سعيد', 'حزين', 'غاضب', 'مفاجأ', 'خائف', 'مقرف', 'محايد']

    def __init__(self):
        model_path = 'models/emotion_model.h5'
        if os.path.exists(model_path):
            self.model = load_model(model_path)
            logging.info("✅ تم تحميل نموذج العواطف")
        else:
            logging.info("🔄 بناء نموذج عواطف جديد...")
            self.model = self.build_model()

    def build_model(self):
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base_model.trainable = False
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.2)(x)
        predictions = Dense(len(self.EMOTIONS), activation='softmax')(x)
        return Model(inputs=base_model.input, outputs=predictions)

    def preprocess_face(self, face_img):
        face_img = cv2.resize(face_img, (224, 224))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = face_img.astype(np.float32) / 255.0
        return np.expand_dims(face_img, axis=0)

    def predict_emotion(self, face_img):
        processed = self.preprocess_face(face_img)
        predictions = self.model.predict(processed, verbose=0)[0]
        emotion_idx = np.argmax(predictions)
        return {
            'emotion': self.EMOTIONS[emotion_idx],
            'confidence': float(predictions[emotion_idx]),
            'probabilities': {self.EMOTIONS[i]: float(predictions[i]) for i in range(7)}
        }