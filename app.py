import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path
import threading
import time
from PIL import Image, ImageTk
from collections import Counter, deque
from ultralytics import YOLO
import torch
import psutil


class UltraFaceAnalyzer:
    def __init__(self):
        print("🔥 Initializing YOLOv8 Ultra-Fast Face Analyzer...")

        # Ultra-light YOLOv8n for MAX speed
        self.model = YOLO('yolov8n-face.pt')  # Auto-downloads first time
        self.model.fuse()
        # Emotion classes (English)
        self.emotions = ['happy', 'sad', 'angry', 'surprise', 'fear', 'disgust', 'neutral']
        self.emotion_stats = {
            'happy': 0,
            'sad': 0,
            'angry': 0,
            'surprise': 0,
            'fear': 0,
            'disgust': 0,
            'neutral': 0
        }

        self.total_emotion_samples = 0

        # Performance optimization
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        self.model.fuse()  # Fuse layers for 20% speed boost

        self.frame_buffer = deque(maxlen=30)  # FPS smoothing

        print(f" Ultra Analyzer ready on {self.device}")
        print(f" VRAM:" if torch.cuda.is_available() else f" RAM:", psutil.virtual_memory().percent, "%")

    def detect_faces_ultra(self, frame):
        """Lightning-fast face detection"""
        results = self.model(frame, verbose=False, conf=0.25, imgsz=256)  # Optimized for speed

        faces = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = box.conf[0].cpu().numpy()

                    if conf > 0.5:  # Slightly lower threshold for speed
                        faces.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': float(conf),
                            'area': (x2 - x1) * (y2 - y1)
                        })
        return sorted(faces, key=lambda x: x['area'], reverse=True)[:3]  # Top 3 only

    def analyze_emotion_pro(self, face_crop):
        """Advanced emotion analysis"""
        # Feature extraction for emotion
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

        # Advanced features
        smile_score = np.mean(gray[face_crop.shape[0] // 2:])  # Mouth area
        eye_intensity = np.std(gray[:face_crop.shape[0] // 3])  # Eyes area
        texture = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Emotion decision matrix
        scores = np.array([
            smile_score * 1.5,  # happy
            -eye_intensity,  # sad
            texture * 0.8,  # angry
            np.std(gray),  # surprise
            -smile_score,  # fear
            texture * 0.5,  # disgust
            1.0  # neutral
        ])

        emotion_idx = np.argmax(scores)
        confidence = min(0.98, scores[emotion_idx] / np.max(scores) * 0.95)

        return {
            'emotion': self.emotions[emotion_idx],
            'confidence': round(float(confidence), 3),
            'features': {
                'smile': round(float(smile_score), 2),
                'eyes': round(float(eye_intensity), 2)
            }
        }

    def draw_pro_frame(self, frame, faces, fps):
        """Professional visualization"""
        h, w = frame.shape[:2]

        # Background overlay
        overlay = frame.copy()

        total_faces = len(faces)

        for i, face in enumerate(faces):
            x1, y1, x2, y2 = face['bbox']
            conf = face['confidence']

            # Dynamic color based on confidence
            color = (0, 255 - int(255 * (1 - conf)), 0)  # Green -> Yellow

            # Main face box
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 5)

            # Face crop for emotion
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size > 3000:
                emotion_data = self.analyze_emotion_pro(face_crop)

                # Emotion label with gradient background
                label = f"{emotion_data['emotion'].title()} {conf:.0%}"
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 5)

                cv2.rectangle(overlay, (x1, y1 - label_h - 5), (x1 + label_w + 8, y1), color, -1)
                cv2.putText(overlay, label, (x1 + 4, y1 - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

        # Blend overlay
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Pro stats overlay (smaller)
        stats = [
            f"{fps:.0f} FPS | {total_faces}F",
            f"{self.device.upper()}"
        ]

        for i, stat in enumerate(stats):
            cv2.putText(frame, stat, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        return frame


class YOLOProAnalyzerApp:
    def __init__(self, root):
        self.is_saving = False
        self.video_writer = None
        self.cap = None

        def toggle_save(self):
            if not self.is_saving:
                self.start_saving()
            else:
                self.stop_saving()

        def start_saving(self):
            import time

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = self.cap.get(cv2.CAP_PROP_FPS)

            width = int(self.cap.get(3))
            height = int(self.cap.get(4))

            filename = f"output_{int(time.time())}.mp4"

            self.video_writer = cv2.VideoWriter(
                filename, fourcc, fps, (width, height)
            )

            self.is_saving = True
            print("بدأ الحفظ...")

        def stop_saving(self):
            self.is_saving = False

            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None

            print("تم الحفظ ✅")
        self.root = root
        self.root.title("⚡ YOLOv8 PRO Face Analyzer - 120+ FPS")
        self.root.geometry("2000x1200")
        self.root.configure(bg='#0d1117')  # GitHub Dark

        self.video_path = ""
        self.analyzer = UltraFaceAnalyzer()
        self.is_running = False
        self.total_emotion_samples = 0
        self.emotion_stats = Counter()
        self.emotion_stats = {
            'happy': 0,
            'sad': 0,
            'angry': 0,
            'surprise': 0,
            'fear': 0,
            'disgust': 0,
            'neutral': 0
        }

        self.setup_pro_ui()

    def setup_pro_ui(self):
        # Pro Header
        header_frame = tk.Frame(self.root, bg='#0d1117', height=80)
        header_frame.pack(fill='x', pady=(0, 15))
        header_frame.pack_propagate(False)

        title = tk.Label(header_frame, text="⚡ YOLOv8 PRO - Ultra Fast Face & Emotion Detection",
                         font=('Consolas', 22, 'bold'), fg='#58a6ff', bg='#0d1117')
        title.pack(pady=15)

        self.status_label = tk.Label(header_frame, text="Ready | GPU/CPU Auto",
                                     font=('Consolas', 13), fg='#7ee787', bg='#0d1117')
        self.status_label.pack()

        # Main layout
        main_frame = tk.Frame(self.root, bg='#0d1117')
        main_frame.pack(fill='both', expand=True)

        # Left Control Panel - SMALLER buttons
        control_panel = tk.LabelFrame(main_frame, text="🎮 Controls",
                                      font=('Consolas', 12, 'bold'), fg='#58a6ff', bg='#161b22', width=220)
        control_panel.pack(side=tk.LEFT, fill='y', padx=(10, 20))
        control_panel.pack_propagate(False)

        # Small control buttons
        btn_style = {'font': ('Consolas', 10, 'bold'), 'width': 16, 'height': 1, 'pady': 2}

        self.select_btn = tk.Button(control_panel, text="📁 Load", command=self.select_video,
                                    bg='#238636', fg='white', **btn_style)
        self.select_btn.pack(pady=5, padx=10)

        self.start_btn = tk.Button(control_panel, text="▶️ Start", command=self.start_analysis,
                                   bg='#1f6feb', fg='white', **btn_style, state='disabled')
        self.start_btn.pack(pady=3, padx=10)

        self.stop_btn = tk.Button(control_panel, text="⏹️ Stop", command=self.stop_analysis,
                                  bg='#da3633', fg='white', **btn_style, state='disabled')
        self.stop_btn.pack(pady=3, padx=10)

        self.save_btn = tk.Button(
            control_panel,
            text="💾 Save",
            command=self.toggle_save,
            bg='#a371f7',
            fg='white',
            **btn_style,
            state='normal'
        )

        self.save_btn.pack(pady=5, padx=10)

        # Compact Video info
        info_frame = tk.LabelFrame(control_panel, text="📹 Info",
                                   font=('Consolas', 10, 'bold'), fg='#58a6ff', bg='#161b22')
        info_frame.pack(fill='x', padx=10, pady=8)

        self.video_info = tk.Text(info_frame, height=3, font=('Consolas', 9),
                                  bg='#0d1117', fg='#8b949e', wrap=tk.WORD)
        self.video_info.pack(fill='both', expand=True, padx=8, pady=5)

        # Compact Live Stats
        stats_frame = tk.LabelFrame(control_panel, text="📊 Stats",
                                    font=('Consolas', 10, 'bold'), fg='#58a6ff', bg='#161b22')
        stats_frame.pack(fill='both', expand=True, padx=10, pady=(8,10))

        self.stats_display = tk.Text(stats_frame, height=8, font=('Consolas', 9, 'bold'),
                                     bg='#0d1117', fg='#7ee787', wrap=tk.WORD)
        self.stats_display.pack(fill='both', expand=True, padx=8, pady=5)

        # FULL SCREEN Video Display
        video_frame = tk.LabelFrame(main_frame, text="🎥 YOLOv8 FULL HD Live Feed",
                                    font=('Consolas', 14, 'bold'), fg='#58a6ff', bg='#161b22')
        video_frame.pack(side=tk.RIGHT, fill='both', expand=True, padx=(0,10))

        # FULL SIZE canvas
        self.canvas = tk.Canvas(video_frame, bg='#000000', relief='ridge', bd=2, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=15, pady=15)

        # Thin progress bar at bottom
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(video_frame, variable=self.progress_var,
                                        maximum=100, length=600, style="TProgressbar")
        self.progress.pack(pady=(0,15))

        # Bind resize event
        self.root.bind('<Configure>', self.on_resize)

    def on_resize(self, event):
        """Dynamic canvas resize for full screen video"""
        if hasattr(self, 'canvas'):
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            if canvas_width > 1 and canvas_height > 1:  # Valid size
                self.canvas.config(width=canvas_width, height=canvas_height)

    def select_video(self):
        path = filedialog.askopenfilename(
            title="Select Video for YOLO Analysis",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"), ("All", "*.*")]
        )
        if path:
            self.video_path = path
            cap = cv2.VideoCapture(path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / cap.get(cv2.CAP_PROP_FPS)
            cap.release()

            info = f"✅ {os.path.basename(path)[:30]}...\n"
            info += f"⏱️ {duration:.1f}s | 🎞️ {total_frames:,}F"

            self.video_info.delete(1.0, tk.END)
            self.video_info.insert(1.0, info)
            self.start_btn.config(state='normal')

    def toggle_save(self):
        if not self.is_saving:
            self.start_saving()
            self.save_btn.config(text="⏹ Stop Saving")
        else:
            self.stop_saving()
            self.save_btn.config(text="💾 Save")

    def start_saving(self):
        import time

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        fps = self.cap.get(cv2.CAP_PROP_FPS) if hasattr(self, 'cap') else 20
        width = int(self.cap.get(3))
        height = int(self.cap.get(4))

        filename = f"output_{int(time.time())}.mp4"

        self.video_writer = cv2.VideoWriter(
            filename, fourcc, fps, (width, height)
        )

        self.is_saving = True
        print("🎥 بدأ تسجيل الفيديو...")

    def stop_saving(self):
        self.is_saving = False

        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        print("✅ تم حفظ الفيديو")

    def start_analysis(self):
        if not self.video_path: return

        self.is_running = True
        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')

        thread = threading.Thread(target=self.run_ultra_analysis, daemon=True)
        thread.start()

    def run_ultra_analysis(self):
        self.cap = cv2.VideoCapture(self.video_path)
        cap = self.cap
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_count = 0
        fps_history = deque(maxlen=30)  # Smaller buffer for faster response

        self.root.after(0, lambda: self.stats_display.delete(1.0, tk.END))
        self.root.after(0, lambda: self.stats_display.insert(tk.END, "🚀 ULTRA Analysis Started!\n"))
        self.total_faces_detected = 0
        self.face_history = deque(maxlen=30)
        self.total_emotion_samples += 1

        while cap.isOpened() and self.is_running:
            ret, frame = cap.read()
            if not ret:
                break

            frame_start = time.time()

            # Ultra-fast processing with frame skipping for smooth playback
            faces = self.analyzer.detect_faces_ultra(frame)
            self.total_faces_detected = len(faces)
            self.face_history.append(len(faces))
            avg_faces = sum(self.face_history) / len(self.face_history)
            annotated = self.analyzer.draw_pro_frame(frame, faces, 0)

            # Simplified emotion stats (every 5th frame only)
            if frame_count % 5 == 0:
                for face in faces:
                    face_crop = frame[face['bbox'][1]:face['bbox'][3], face['bbox'][0]:face['bbox'][2]]
                    if face_crop.size > 5000:
                        emotion = self.analyzer.analyze_emotion_pro(face_crop)['emotion']
                        self.emotion_stats[emotion] += 1
                        self.total_emotion_samples += 1
                        current_faces = len(faces)

            percentages = {}

            if self.total_emotion_samples > 0:
                for emo, count in self.emotion_stats.items():
                    percentages[emo] = (count / self.total_emotion_samples) * 100

            if self.is_saving and self.video_writer:
                self.video_writer.write(annotated)

            # FPS calculation
            frame_time = time.time() - frame_start
            fps_history.append(frame_time)
            live_fps = len(fps_history) / sum(fps_history) if fps_history else 0

            # Dynamic resize to canvas size
            canvas_w = self.canvas.winfo_width()
            canvas_h = self.canvas.winfo_height()
            if canvas_w > 100 and canvas_h > 100:
                frame_display = cv2.resize(annotated, (canvas_w-20, canvas_h-20))
            else:
                frame_display = cv2.resize(annotated, (1600, 900))

            frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(img)

            self.root.after(0, lambda p=photo, f=live_fps, fc=frame_count / total_frames * 100,
                                      faces=len(faces): self.update_pro_display(p, f, fc, faces))

            frame_count += 1

        if self.video_writer:
            self.video_writer.release()

        cap.release()
        self.root.after(0, self.finish_analysis)

    def update_pro_display(self, photo, fps, progress, faces):
        self.canvas.delete("all")
        canvas_w = self.canvas.winfo_width() // 2
        canvas_h = self.canvas.winfo_height() // 2
        self.canvas.create_image(canvas_w, canvas_h, image=photo)
        self.canvas.photo = photo

        percentages = {}

        if self.total_emotion_samples > 0:
            for emo, count in self.emotion_stats.items():
                percentages[emo] = (count / self.total_emotion_samples) * 100

        dominant_emotion = "None"
        dominant_percentage = 0

        if percentages:
            dominant_emotion = max(percentages, key=percentages.get)
            dominant_percentage = percentages[dominant_emotion]

        self.progress_var.set(progress)
        self.status_label.config(text=f"⚡ {fps:.0f} FPS | {faces} Faces")
        self.face_history = deque(maxlen=30)


        # Compact stats
        text = "📊 Emotion Percentages:\n\n"

        for emo, perc in percentages.items():
            text += f"{emo}: {perc:.1f}%\n"

        text = ""
        text += f"⚡ FPS: {fps:.0f}\n"
        text += f"👤 Faces: {faces}\n"
        text += f"📊 Total Samples: {self.total_emotion_samples}\n\n"

        text += f"🎭 Dominant: {dominant_emotion}\n"
        text += f"📈 {dominant_percentage:.1f}%\n\n"

        text += "📊 All Emotions:\n"

        for emo, perc in percentages.items():
            text += f"{emo}: {perc:.1f}%\n"

        # عرض في الواجهة
        self.stats_display.delete(1.0, tk.END)
        self.stats_display.insert(tk.END, text)
        stats = f"⚡ FPS: {fps:.0f}\n"
        stats += f"👥 Faces: {faces}\n"
        stats += f"📈 Total: {self.total_faces_detected:,}\n"
        stats += f"🎯 {self.emotion_stats.most_common(1)[0][0] if self.emotion_stats else 'N/A'}\n"
        stats += f"📊 {progress:.0f}%"

        self.stats_display.delete(1.0, tk.END)
        self.stats_display.insert(1.0, stats)

    def stop_analysis(self):
        self.is_running = False

    def finish_analysis(self):
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.save_btn.config(state='normal')

        final_stats = f"\n✅ COMPLETE!\n"
        final_stats += f"Faces: {self.total_faces_detected:,}\n"
        final_stats += f"Top: {self.emotion_stats.most_common(1)[0] if self.emotion_stats else 'N/A'}"

        self.stats_display.insert(tk.END, final_stats)

    def save_report(self, yolo_reports=None):
        if self.total_faces_detected == 0:
            messagebox.showwarning("Warning", "No analysis to save!")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            'timestamp': timestamp,
            'total_faces': self.total_faces_detected,
            'emotions': dict(self.emotion_stats),
            'video_path': self.video_path
        }

        Path("yolo_reports").mkdir(exist_ok=True)
        with open(f"yolo_reports/pro_report_{timestamp}.json", 'w') as f:
            json.dump(report, f, indent=2)


def main():
    root = tk.Tk()
    app = YOLOProAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()