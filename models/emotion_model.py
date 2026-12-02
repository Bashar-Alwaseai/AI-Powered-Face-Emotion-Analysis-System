import tensorflow as tf
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import cv2


class EmotionDetector:
    EMOTIONS = ['سعيد', 'حزين', 'غاضب', 'مفاجأ', 'خائف', 'مقرف', 'محايد']

    def __init__(self):
        self.model = self.build_model()

    def build_model(self):
        """بناء نموذج متقدم لتحليل العواطف"""
        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base_model.trainable = False

        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.2)(x)
        predictions = Dense(len(self.EMOTIONS), activation='softmax')(x)

        model = Model(inputs=base_model.input, outputs=predictions)
        return model

    def preprocess_face(self, face_img):
        """تحضير صورة الوجه للتحليل"""
        face_img = cv2.resize(face_img, (224, 224))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = face_img / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        return face_img

    def predict_emotion(self, face_img):
        """توقع العاطفة"""
        processed_face = self.preprocess_face(face_img)
        predictions = self.model.predict(processed_face, verbose=0)[0]
        emotion_idx = np.argmax(predictions)
        confidence = predictions[emotion_idx]

        return {
            'emotion': self.EMOTIONS[emotion_idx],
            'confidence': float(confidence),
            'all_probabilities': {self.EMOTIONS[i]: float(predictions[i]) for i in range(len(self.EMOTIONS))}
        }