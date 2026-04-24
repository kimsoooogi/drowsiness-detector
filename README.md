# 😴 Drowsiness Detection Module

> MediaPipe Face Mesh 기반 실시간 졸음 감지 모듈

---

## 📦 설치

```bash
pip install mediapipe opencv-python numpy
```

## 🚀 실행

```bash
# 실시간 웹캠 실행
python drowsiness_detector.py

# Face Mesh 전체 표시
# 코드 내 run(show_mesh=True) 로 변경

# 로직 단위 테스트 (웹캠 불필요)
python drowsiness_detector.py test
```

---

## 🧠 감지 원리

### EAR (Eye Aspect Ratio)
```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
```
눈이 감길수록 수직 거리가 줄어 EAR 값이 낮아집니다.

| 상태 | EAR 범위 |
|------|---------|
| 눈 뜸 | 0.25 ~ 0.40 |
| 눈 감김 | < 0.20 |

### MAR (Mouth Aspect Ratio)
입이 벌어질수록 값이 커집니다. `MAR > 0.60` → 하품으로 판정.

### PERCLOS
일정 시간 창(150 프레임) 내 눈이 감긴 비율.  
`PERCLOS ≥ 35%` → 졸음 경고.

---

## 🚦 판정 단계

| 상태 | 조건 |
|------|------|
| `AWAKE` | 정상 |
| `DROWSY` | EAR < 0.20 연속 20프레임, 또는 하품 15프레임, 또는 PERCLOS ≥ 35% |
| `SLEEPING` | EAR < 0.20 연속 50프레임 |

---

## 📁 파일 구조

```
drowsiness_detector.py
├── euclidean()          # 거리 계산
├── eye_aspect_ratio()   # EAR 계산
├── mouth_aspect_ratio() # MAR 계산
├── DrowsinessTracker    # 상태 관리 클래스
├── draw_*()             # 시각화 함수
├── run()                # 메인 루프
└── test_tracker()       # 단위 테스트
```

---

## 🔧 임계값 조정

`DrowsinessTracker` 클래스 상단의 상수를 수정하세요:

```python
EAR_THRESH   = 0.20   # 눈 감김 판정 임계값
MAR_THRESH   = 0.60   # 하품 판정 임계값
EAR_CONSEC   = 20     # DROWSY 판정 연속 프레임 수
SLEEP_CONSEC = 50     # SLEEPING 판정 연속 프레임 수
```

---

## 📈 포트폴리오 확장 아이디어

- [ ] 경고음 추가 (`playsound` 또는 `pygame`)
- [ ] 감지 로그 CSV 저장 → EDA / 시각화
- [ ] FastAPI 서버로 래핑 → 두부 프로젝트 아키텍처와 연결
- [ ] 조도 변화 대응 (히스토그램 평활화 전처리)
- [ ] ONNX로 경량화 → 엣지 디바이스 배포
