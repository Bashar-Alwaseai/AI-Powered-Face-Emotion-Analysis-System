import cv2
import time
import numpy as np
from .detectors import FaceDetector, EmotionDetector
from datetime import datetime


class VideoProcessor:
    def __init__(self):
        self.face_detector = FaceDetector()
        self.emotion_detector = EmotionDetector()
        self.seen_faces = {}  # قاموس لتتبع الوجوه المُشاهدة: {face_id: frame_number}
        self.next_face_id = 0

    def get_face_signature(self, bbox, frame_num):
        """إنشاء توقيع فريد للوجه بناءً على الموقع والإطار"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        width = x2 - x1
        height = y2 - y1

        # توقيع = (مركز_x, مركز_y, العرض, الارتفاع, رقم_الإطار)
        return (center_x, center_y, width, height, frame_num)

    def is_new_face(self, bbox, frame_num, tolerance=50):
        """التحقق إذا كان الوجه جديداً أم لا"""
        signature = self.get_face_signature(bbox, frame_num)
        center_x, center_y, width, height, _ = signature

        for seen_sig, face_id in self.seen_faces.items():
            seen_center_x, seen_center_y, seen_w, seen_h, seen_frame = seen_sig

            # حساب المسافة بين مراكز الوجوه
            distance = np.sqrt((center_x - seen_center_x) ** 2 + (center_y - seen_center_y) ** 2)

            # التحقق من التشابه في الحجم
            size_similar = abs(width - seen_w) < tolerance and abs(height - seen_h) < tolerance

            # إذا كان الوجه قريب من وجه سابق في نفس الإطار أو قريب جداً
            if distance < tolerance and size_similar:
                return False, face_id

        return True, self.next_face_id

    def process_video(self, video_path):
        start_time = time.time()
        cap = cv2.VideoCapture(video_path)

        total_faces = 0
        emotions_count = {emo: 0 for emo in ['happy', 'sad', 'angry', 'surprise', 'fear', 'disgust', 'neutral']}
        frame_faces = []
        unique_faces = []  # قائمة بالوجوه الفريدة

        frame_count = 0
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"🎥 معالجة فيديو: {total_frames} إطار، {fps} fps")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            if frame_count % max(1, fps // 2) == 0:  # كل ثانية / 2
                faces = self.analyze_frame(frame, frame_count)
                frame_faces.extend(faces)

                for face in faces:
                    total_faces += 1  # عد كل وجه فريد
                    emotion = face['emotion']
                    emotions_count[emotion] += 1
                    unique_faces.append(face)

            frame_count += 1
            if frame_count % 30 == 0:
                print(f"⏳ {frame_count}/{total_frames} - وجوه فريدة: {total_faces}")

        cap.release()

        total_detected = sum(emotions_count.values())
        percentages = {k: round((v / total_detected) * 100, 2) if total_detected > 0 else 0
                       for k, v in emotions_count.items()}

        positive_emotions = ['happy', 'neutral']  # تصحيح الأسماء لتطابق emotions_count
        negative_emotions = ['sad', 'angry', 'fear', 'disgust']

        acceptance_rate = sum(percentages[emo] for emo in positive_emotions if emo in percentages)
        rejection_rate = sum(percentages[emo] for emo in negative_emotions if emo in percentages)

        processing_time = time.time() - start_time

        return {
            'total_unique_faces': total_faces,  # تغيير الاسم للتوضيح
            'emotions': emotions_count,
            'percentages': percentages,
            'acceptance_rate': round(acceptance_rate, 2),
            'rejection_rate': round(rejection_rate, 2),
            'frame_faces': frame_faces[-20:],
            'unique_faces': unique_faces[-20:],  # آخر 20 وجه فريد
            'processing_time': round(processing_time, 2),
            'video_duration': round(total_frames / fps, 2)
        }

    def analyze_frame(self, frame, frame_num):
        faces = self.face_detector.detect_faces(frame)
        frame_results = []

        for face_info in faces:
            x1, y1, x2, y2 = face_info['bbox']
            bbox = (x1, y1, x2, y2)

            # التحقق إذا كان الوجه جديداً
            is_new, face_id = self.is_new_face(bbox, frame_num)

            if is_new:
                face_img = frame[y1:y2, x1:x2]

                if face_img.size > 10000:  # حجم كافي
                    emotion_result = self.emotion_detector.predict_emotion(face_img)

                    result = {
                        'face_id': face_id,
                        'bbox': face_info['bbox'],
                        'confidence': face_info['confidence'],
                        'emotion': emotion_result['emotion'],
                        'confidence_score': emotion_result['confidence'],
                        'frame_detected': frame_num
                    }

                    # حفظ توقيع الوجه الجديد
                    signature = self.get_face_signature(bbox, frame_num)
                    self.seen_faces[signature] = face_id
                    self.next_face_id += 1

                    frame_results.append(result)

        return frame_results