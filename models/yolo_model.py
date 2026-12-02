from ultralytics import YOLO
import cv2
import numpy as np
from mediapipe import solutions
from mediapipe.framework import detections_pb2


class FaceDetector:
    def __init__(self):
        # تحميل نموذج YOLO
        self.model = YOLO('yolov8n.pt')
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def detect_faces_yolo(self, frame):
        """كشف الوجوه باستخدام YOLO"""
        results = self.model(frame, classes=0)  # class 0 = person

        faces = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    if confidence > 0.5:
                        faces.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(confidence)
                        })
        return faces

    def detect_faces_mediapipe(self, frame):
        """كشف الوجوه باستخدام MediaPipe (أكثر دقة)"""
        face_detection = solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)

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
                    'bbox': [x1, y1, x2, y2],
                    'confidence': detection.score[0]
                })
        return faces