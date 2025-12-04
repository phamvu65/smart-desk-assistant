"""
posture_ai.py
-------------
AI Guard cho tư thế ngồi:

- Bật webcam
- Dùng MediaPipe Pose lấy keypoint
- Tính neck_dist (khoảng cách tai -> vai)
- Dùng hysteresis + thời gian cho phép để kết luận GOOD/BAD
- Cảnh báo bằng overlay + (tuỳ chọn) giọng nói
- Gửi trạng thái lên Backend (Java server) bằng HTTP (non-blocking)

Yêu cầu:
    pip install opencv-python mediapipe requests
    (tuỳ chọn) pip install pyttsx3
"""

import cv2
import mediapipe as mp
import time
import requests
import threading
from datetime import datetime

# =========================
# CẤU HÌNH
# =========================

# URL backend Java của bạn
BACKEND_URL = "http://localhost:8080/api/v1/posture"  # đổi sang IP/Domain thật

DEVICE_KEY = "AI_LAPTOP_01"
CHILD_ID = "CHILD_001"

# Ngưỡng gù lưng (neck_dist) – bạn chỉnh theo cơ thể và camera của bạn
THRESHOLD_GU_LUNG = 130     # pixel, càng lớn thì phải cúi nhiều mới báo BAD
HYSTERESIS_MARGIN = 10      # vùng đệm để tránh nhảy GOOD/BAD liên tục

THOI_GIAN_CHO_PHEP = 5      # Giây cho phép ngồi sai trước khi cảnh báo
NHAC_LAI_SAU = 15           # Mỗi bao nhiêu giây nhắc lại 1 lần

USE_VOICE_WARNING = True    # Bật/tắt cảnh báo bằng giọng nói


# =========================
# TEXT-TO-SPEECH (TUỲ CHỌN)
# =========================
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    USE_VOICE_WARNING = False
    print("[WARN] pyttsx3 chưa được cài, sẽ không dùng giọng nói.")


def speak_warning():
    if not (USE_VOICE_WARNING and TTS_AVAILABLE):
        return
    try:
        engine = pyttsx3.init()
        engine.say("Please sit up straight")
        engine.runAndWait()
        engine.stop()
    except Exception:
        pass


def speak_warning_thread():
    threading.Thread(target=speak_warning, daemon=True).start()


# =========================
# GỬI DỮ LIỆU LÊN BACKEND
# =========================

def send_to_backend(status, neck_dist):
    """
    Gửi dữ liệu posture lên backend bằng luồng riêng (tránh lag camera).
    Payload chuẩn hoá cho server Java.
    """
    def _send():
        try:
            payload = {
                "deviceKey": DEVICE_KEY,
                "childId": CHILD_ID,
                "status": status,                # "GOOD" / "BAD"
                "neckDist": int(neck_dist),      # đơn giản: neck_dist pixel
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }
            # Timeout ngắn để không block UI
            requests.post(BACKEND_URL, json=payload, timeout=0.7)
        except Exception as e:
            print("!! LỖI gửi Backend:", e)

    threading.Thread(target=_send, daemon=True).start()


# =========================
# MAIN
# =========================

def main():
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Không mở được camera.")
        return

    start_time_wrong = 0.0
    last_speech_time = 0.0
    status = "GOOD"
    prev_status_sent = ""  # để tránh spam backend

    print(">> Posture AI Guard đang chạy... Nhấn 'q' để thoát")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Lật gương cho tự nhiên
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Vẽ nền header
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)

        # Chuyển sang RGB cho MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Chỉ cần tọa độ Y của tai & vai
            # 7: LEFT_EAR, 8: RIGHT_EAR, 11: LEFT_SHOULDER, 12: RIGHT_SHOULDER
            l_ear_y = landmarks[7].y * h
            r_ear_y = landmarks[8].y * h
            l_shldr_y = landmarks[11].y * h
            r_shldr_y = landmarks[12].y * h

            mid_ear = (l_ear_y + r_ear_y) / 2.0
            mid_shldr = (l_shldr_y + r_shldr_y) / 2.0
            neck_dist = mid_shldr - mid_ear

            # --- LOGIC HYSTERESIS ---
            lower = THRESHOLD_GU_LUNG - HYSTERESIS_MARGIN
            upper = THRESHOLD_GU_LUNG + HYSTERESIS_MARGIN

            if neck_dist < lower:
                status = "BAD"
            elif neck_dist > upper:
                status = "GOOD"
            # Nếu nằm giữa [lower, upper] thì giữ nguyên status cũ

            # --- GỬI LÊN BACKEND (chỉ khi đổi trạng thái) ---
            if status != prev_status_sent:
                send_to_backend(status, neck_dist)
                prev_status_sent = status

            # --- XỬ LÝ CẢNH BÁO & THỜI GIAN ---
            if status == "BAD":
                if start_time_wrong == 0:
                    start_time_wrong = time.time()
                duration = time.time() - start_time_wrong

                if duration > THOI_GIAN_CHO_PHEP:
                    cv2.putText(frame, "CANH BAO!!!", (50, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)

                    # Nhắc bằng giọng nói cách nhau NHAC_LAI_SAU giây
                    if time.time() - last_speech_time > NHAC_LAI_SAU:
                        speak_warning_thread()
                        last_speech_time = time.time()
                else:
                    remain = int(THOI_GIAN_CHO_PHEP - duration)
                    cv2.putText(frame, f"Wait: {remain}s", (20, 400),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
            else:
                start_time_wrong = 0

            # --- VẼ THÔNG TIN LÊN MÀN HÌNH ---
            color = (0, 255, 0) if status == "GOOD" else (0, 0, 255)
            cv2.putText(frame, f"STATUS: {status}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(frame, f"Dist: {int(neck_dist)}", (350, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )
        else:
            cv2.putText(frame, "No person detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow("Posture AI Guard", frame)
        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Đã thoát Posture AI Guard.")


if __name__ == "__main__":
    main()
