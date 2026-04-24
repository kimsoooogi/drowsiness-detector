"""
졸음 감지 모듈 (Drowsiness Detection Module)
=============================================
MediaPipe Face Mesh 기반으로 눈·입 랜드마크를 분석하여
실시간 졸음 상태를 감지합니다.

감지 지표:
  - EAR (Eye Aspect Ratio)  : 눈 깜빡임 / 눈 감음 감지
  - MAR (Mouth Aspect Ratio): 하품 감지
  - PERCLOS                 : 일정 시간 내 눈 감긴 비율 (고급 지표)

설치:
  pip install mediapipe opencv-python numpy
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time


# ─────────────────────────────────────────────
# 1. 랜드마크 인덱스 정의 (MediaPipe Face Mesh 468점)
# ─────────────────────────────────────────────

# 왼쪽 눈: [위, 아래, 좌, 우, 위대각, 아래대각]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
# 오른쪽 눈
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# 입술 (상순 중앙, 하순 중앙, 입꼬리 좌, 입꼬리 우)
MOUTH     = [13, 14, 78, 308, 82, 87, 312, 317]

# 시각화용 전체 윤곽
LEFT_EYE_ALL  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
RIGHT_EYE_ALL = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
MOUTH_ALL     = [61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95]


# ─────────────────────────────────────────────
# 2. 핵심 수식 함수
# ─────────────────────────────────────────────

def euclidean(p1, p2) -> float:
    """두 랜드마크 점 사이의 유클리드 거리"""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_indices, frame_w, frame_h) -> float:
    """
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    
    값이 낮을수록 눈이 감긴 상태.
    일반적으로 EAR < 0.20 이면 눈 감김으로 판정.
    """
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * frame_w, lm.y * frame_h))

    # 수직 거리 두 쌍
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    # 수평 거리
    h  = euclidean(pts[0], pts[3])

    ear = (v1 + v2) / (2.0 * h + 1e-6)
    return ear


def mouth_aspect_ratio(landmarks, frame_w, frame_h) -> float:
    """
    MAR = 세로 개구 거리 / 가로 너비
    
    값이 클수록 입이 크게 벌어진 상태 (하품).
    일반적으로 MAR > 0.6 이면 하품으로 판정.
    """
    pts = []
    for idx in MOUTH:
        lm = landmarks[idx]
        pts.append((lm.x * frame_w, lm.y * frame_h))

    # 상하 거리 (여러 쌍 평균)
    vert = (euclidean(pts[0], pts[1])
          + euclidean(pts[4], pts[6])
          + euclidean(pts[5], pts[7])) / 3.0
    # 좌우 너비
    horiz = euclidean(pts[2], pts[3])

    mar = vert / (horiz + 1e-6)
    return mar


# ─────────────────────────────────────────────
# 3. 상태 추적 클래스
# ─────────────────────────────────────────────

class DrowsinessTracker:
    """
    프레임별 EAR / MAR 값을 누적하여
    졸음 상태를 단계적으로 판단합니다.

    상태:
      AWAKE     → 정상
      DROWSY    → 졸음 주의
      SLEEPING  → 위험 (즉시 경고)
    """

    # 임계값
    EAR_THRESH    = 0.20   # 이 값 미만이면 '눈 감김'
    MAR_THRESH    = 0.60   # 이 값 초과면 '하품'
    EAR_CONSEC    = 20     # 연속 N 프레임 눈 감기면 DROWSY
    SLEEP_CONSEC  = 50     # 연속 N 프레임 눈 감기면 SLEEPING
    YAWN_CONSEC   = 15     # 연속 N 프레임 하품이면 DROWSY
    PERCLOS_WIN   = 150    # PERCLOS 계산 윈도우 (프레임 수)
    PERCLOS_THRESH= 0.35   # 35% 이상 눈 감기면 DROWSY

    def __init__(self):
        self.ear_counter   = 0
        self.yawn_counter  = 0
        self.perclos_buf   = deque(maxlen=self.PERCLOS_WIN)
        self.state         = "AWAKE"
        self.alerts        = []          # 최근 경고 로그
        self.ear_history   = deque(maxlen=60)
        self.mar_history   = deque(maxlen=60)

    def update(self, ear: float, mar: float) -> dict:
        """
        매 프레임 호출. EAR / MAR 입력 → 상태 반환.
        """
        eye_closed = ear < self.EAR_THRESH
        yawning    = mar > self.MAR_THRESH

        # 히스토리 저장
        self.ear_history.append(ear)
        self.mar_history.append(mar)

        # PERCLOS 업데이트
        self.perclos_buf.append(1 if eye_closed else 0)
        perclos = sum(self.perclos_buf) / len(self.perclos_buf) if self.perclos_buf else 0.0

        # 눈 감김 카운터
        if eye_closed:
            self.ear_counter += 1
        else:
            self.ear_counter = 0

        # 하품 카운터
        if yawning:
            self.yawn_counter += 1
        else:
            self.yawn_counter = max(0, self.yawn_counter - 1)

        # 상태 판정 (우선순위: SLEEPING > DROWSY > AWAKE)
        if self.ear_counter >= self.SLEEP_CONSEC:
            new_state = "SLEEPING"
        elif (self.ear_counter >= self.EAR_CONSEC
              or self.yawn_counter >= self.YAWN_CONSEC
              or perclos >= self.PERCLOS_THRESH):
            new_state = "DROWSY"
        else:
            new_state = "AWAKE"

        if new_state != self.state:
            self.alerts.append({
                "time": time.strftime("%H:%M:%S"),
                "from": self.state,
                "to":   new_state,
            })
        self.state = new_state

        return {
            "state":       self.state,
            "ear":         round(ear, 3),
            "mar":         round(mar, 3),
            "perclos":     round(perclos, 3),
            "ear_counter": self.ear_counter,
            "yawning":     yawning,
        }


# ─────────────────────────────────────────────
# 4. 시각화 헬퍼
# ─────────────────────────────────────────────

STATE_STYLE = {
    "AWAKE":    {"color": (100, 220, 100),  "label": "AWAKE ✓",    "bg": (0, 60, 0)},
    "DROWSY":   {"color": (0, 200, 255),    "label": "DROWSY ⚠",   "bg": (60, 50, 0)},
    "SLEEPING": {"color": (60, 60, 255),    "label": "SLEEPING ✗", "bg": (0, 0, 80)},
}


def draw_eye_contour(frame, landmarks, eye_indices, color, frame_w, frame_h):
    pts = np.array(
        [(int(landmarks[i].x * frame_w), int(landmarks[i].y * frame_h)) for i in eye_indices],
        dtype=np.int32
    )
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)


def draw_mouth_contour(frame, landmarks, mouth_indices, color, frame_w, frame_h):
    pts = np.array(
        [(int(landmarks[i].x * frame_w), int(landmarks[i].y * frame_h)) for i in mouth_indices],
        dtype=np.int32
    )
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)


def draw_hud(frame, info: dict):
    """상단 HUD 오버레이"""
    state  = info["state"]
    style  = STATE_STYLE[state]
    color  = style["color"]
    h, w   = frame.shape[:2]

    # 상태 배너
    cv2.rectangle(frame, (0, 0), (w, 40), style["bg"], -1)
    cv2.putText(frame, style["label"], (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    # 수치 패널
    metrics = [
        f"EAR : {info['ear']:.3f}",
        f"MAR : {info['mar']:.3f}",
        f"PERCLOS : {info['perclos']*100:.1f}%",
        f"Eye cnt : {info['ear_counter']}",
    ]
    for i, txt in enumerate(metrics):
        cv2.putText(frame, txt, (10, 70 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 200, 220), 1, cv2.LINE_AA)

    # 하품 표시
    if info["yawning"]:
        cv2.putText(frame, "YAWNING", (w - 130, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)

    # SLEEPING 경고 테두리
    if state == "SLEEPING":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 220), 4)

    return frame


# ─────────────────────────────────────────────
# 5. 메인 실행
# ─────────────────────────────────────────────

def run(camera_index: int = 0, show_mesh: bool = False):
    """
    웹캠을 열고 실시간 졸음 감지를 실행합니다.

    Args:
        camera_index : 카메라 번호 (보통 0)
        show_mesh    : True 면 전체 Face Mesh 표시
    """
    mp_face_mesh = mp.solutions.face_mesh
    mp_draw      = mp.solutions.drawing_utils
    mp_styles    = mp.solutions.drawing_styles

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,       # 눈 홍채 랜드마크 포함
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap     = cv2.VideoCapture(camera_index)
    tracker = DrowsinessTracker()

    print("=" * 50)
    print("졸음 감지 시작  |  종료: Q 키")
    print("=" * 50)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)           # 거울 모드
        h, w    = frame.shape[:2]
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result  = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            lms = result.multi_face_landmarks[0].landmark

            # EAR / MAR 계산
            ear_l = eye_aspect_ratio(lms, LEFT_EYE,  w, h)
            ear_r = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
            ear   = (ear_l + ear_r) / 2.0
            mar   = mouth_aspect_ratio(lms, w, h)

            info  = tracker.update(ear, mar)

            # 랜드마크 그리기
            if show_mesh:
                mp_draw.draw_landmarks(
                    frame,
                    result.multi_face_landmarks[0],
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style(),
                )

            # 눈·입 윤곽 강조
            eye_color   = (60, 60, 255) if ear < DrowsinessTracker.EAR_THRESH else (100, 220, 100)
            mouth_color = (0, 200, 255) if mar > DrowsinessTracker.MAR_THRESH  else (180, 180, 180)
            draw_eye_contour(frame, lms, LEFT_EYE_ALL,  eye_color, w, h)
            draw_eye_contour(frame, lms, RIGHT_EYE_ALL, eye_color, w, h)
            draw_mouth_contour(frame, lms, MOUTH_ALL,   mouth_color, w, h)

            draw_hud(frame, info)

        else:
            # 얼굴 미감지
            cv2.putText(frame, "No face detected", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 255), 2, cv2.LINE_AA)

        cv2.imshow("Drowsiness Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

    # 세션 요약 출력
    print("\n[ 세션 경고 로그 ]")
    if tracker.alerts:
        for a in tracker.alerts:
            print(f"  {a['time']}  {a['from']} → {a['to']}")
    else:
        print("  경고 없음")


# ─────────────────────────────────────────────
# 6. 단위 테스트 (웹캠 없이 로직 검증)
# ─────────────────────────────────────────────

def test_tracker():
    """
    웹캠 없이 DrowsinessTracker 로직만 검증합니다.
    pytest drowsiness_detector.py::test_tracker 로 실행 가능.
    """
    tracker = DrowsinessTracker()

    # 정상 상태 시뮬레이션
    for _ in range(30):
        info = tracker.update(ear=0.30, mar=0.20)
    assert info["state"] == "AWAKE", f"Expected AWAKE, got {info['state']}"

    # 눈 감음 → DROWSY 전환 시뮬레이션
    for _ in range(DrowsinessTracker.EAR_CONSEC + 1):
        info = tracker.update(ear=0.15, mar=0.20)
    assert info["state"] == "DROWSY", f"Expected DROWSY, got {info['state']}"

    # 눈 오래 감음 → SLEEPING
    for _ in range(DrowsinessTracker.SLEEP_CONSEC + 1):
        info = tracker.update(ear=0.10, mar=0.20)
    assert info["state"] == "SLEEPING", f"Expected SLEEPING, got {info['state']}"

    # 눈 뜸 → AWAKE 복귀
    tracker.ear_counter = 0
    for _ in range(10):
        info = tracker.update(ear=0.35, mar=0.20)
    assert info["state"] == "AWAKE", f"Expected AWAKE after recovery"

    print("✅ 모든 테스트 통과")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_tracker()
    else:
        # show_mesh=True 로 바꾸면 전체 Face Mesh 표시
        run(camera_index=0, show_mesh=False)
