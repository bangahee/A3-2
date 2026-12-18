# 영상 속 움직이는 사람·물건 추적 (OpenCV 전용)

딥러닝 없이 **OpenCV 고전 컴퓨터 비전 기법만으로** 구현한 실시간 객체 추적 애플리케이션입니다. 배경 차분으로 움직이는 물체를 감지하고, 중심점 거리 기반 `Tracker`로 고유 ID를 부여하여 이동 경로를 그리며, 특징점 매칭(ORB/SIFT)으로 미리 등록한 물체를 재인식합니다. 그리고 이 방법들이 **겹침, 가림, 조명 변화**에서 어떻게 실패하는지 정량적으로 측정하여 "왜 딥러닝이 필요한가"를 분석했습니다.

프로젝트는 **구현 → 측정 → 분석**의 3단계로 진행됩니다.

1. **구현**: 영상 입출력, 배경 차분, 객체 감지, `Tracker` 클래스, 특징점 매칭
2. **측정**: 조건별(겹침, 정지, 조명 변화) ID Switch와 추적 실패, 조건별(회전, 가림) 특징점 매칭률
3. **분석**: 고전적 컴퓨터 비전의 한계와 딥러닝이 필요한 이유 ([`reports/ANALYSIS_REPORT.md`](reports/ANALYSIS_REPORT.md))

## 설치 방법

Python 3.10 이상이 필요합니다.

```bash
git clone https://github.com/bangahee/A3-2.git
cd A3-2
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, opencv-python, matplotlib
```

SIFT는 OpenCV 4.4부터 기본 `opencv-python`에 포함되어 있으므로 `opencv-contrib-python`이 없어도 `--method sift`를 사용할 수 있습니다.

## 데이터 준비

### 테스트 영상 (CAVIAR, 커밋하지 않음)

보고서의 측정은 공개 데이터셋 [CAVIAR](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/)의 실제 감시 영상 5개(약 27 MB)로 했습니다. 용량 때문에 저장소에는 넣지 않았으므로 아래 명령어로 `videos/`에 내려받습니다.

```bash
mkdir -p videos && cd videos
B=https://homepages.inf.ed.ac.uk/rbf
curl -LO $B/CAVIARDATA1/Walk1/Walk1.mpg
curl -LO $B/CAVIARDATA1/Meet_WalkSplit/Meet_WalkSplit.mpg
curl -LO $B/CAVIARDATA1/Browse_WhileWaiting1/Browse_WhileWaiting1.mpg
curl -LO $B/CAVIARDATA2/EnterExitCrossingPaths1cor/EnterExitCrossingPaths1cor.mpg
curl -LO $B/CAVIARDATA2/EnterExitCrossingPaths2cor/EnterExitCrossingPaths2cor.mpg
cd ..

# 조명 급변 영상 만들기 (실제 영상에 밝기 변화를 합성)
python make_lighting_video.py --source videos/EnterExitCrossingPaths2cor.mpg \
    --events 120:1.6 200:1.0 280:0.6 360:1.0 440:1.6
```

데이터 출처: EC Funded CAVIAR project/IST 2001 37540 (CC BY-SA).

### 타깃 이미지 (커밋됨)

`targets/box.png`, `targets/box_in_scene.png`는 [OpenCV 공식 예제 이미지](https://github.com/opencv/opencv/tree/4.x/samples/data)(Apache-2.0)입니다.

## 실행 방법

```bash
# 0. 단위 테스트 (Tracker, 추적 로그 분석)
python -m unittest discover tests -v

# 1. 웹캠으로 실행
python main.py

# 2. 비디오 파일로 실행 + 전경 마스크 창 함께 보기 (CAVIAR는 저해상도라 --min-area 300 권장)
python main.py --source videos/EnterExitCrossingPaths2cor.mpg --min-area 300 --show-mask

# 2-1. 창 없이 끝까지 처리하여 추적 로그와 결과 영상 만들기 (측정 재현용)
python main.py --source videos/EnterExitCrossingPaths2cor.mpg --min-area 300 --headless \
    --output outputs/EnterExitCrossingPaths2cor.mp4

# 3. 배경 학습률 비교 (최소 3가지 값): 표와 그래프로 측정
python experiments.py --source videos/EnterExitCrossingPaths2cor_light.mp4 --sweep learning-rate \
    --values -1 0.001 0.01 0.1 --event-frame 120 --frames 110 125 160 290 --min-area 300

# 3-1. 모폴로지 커널 크기 비교 ('열림x닫힘')
python experiments.py --source videos/EnterExitCrossingPaths1cor.mpg --sweep kernel \
    --values 0x0 3x9 5x15 7x21 --frames 100 210 300 --min-area 300

# 3-2. 추적 로그에서 ID Switch / 추적 실패 후보 찾기 (main.py 실행 후)
python analyze_tracks.py logs/tracks_EnterExitCrossingPaths2cor.csv --condition "두 객체 겹침"

# 3-3. 후보 구간을 프레임 격자 이미지로 확인
python contact_sheet.py outputs/EnterExitCrossingPaths2cor.mp4 --start 186 --end 246 --step 10 \
    --out figures/evidence_crossing_id_switch.jpg

# 4. 타깃 물체 재인식 켜기
python main.py --source 0 --target targets/box.png

# 5. 특징점 매칭 성능 측정 (보고서 2절 표): 합성 조건 + 실제 장면
python measure_features.py --target targets/box.png --synthetic --scene targets/box_in_scene.png --method orb
python measure_features.py --target targets/box.png --synthetic --scene targets/box_in_scene.png --method sift
#    직접 찍은 사진 5장으로 측정할 때
python measure_features.py --target my_object.jpg \
    --images front.jpg rot30.jpg rot60.jpg occ30.jpg occ50.jpg
```

### 키보드 조작

| 키 | 동작 |
|---|---|
| `q` | 종료 |
| `s` | 현재 프레임을 `snapshots/`에 저장 |
| `p` | 일시정지 / 재개 |

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--source` | `0` | 웹캠 번호 또는 비디오 파일 경로 |
| `--learning-rate` | `-1` | 배경 학습률 (-1 자동, 0 학습 안 함, 1 매 프레임 새로 학습) |
| `--open-kernel` / `--close-kernel` | `3` / `9` | 모폴로지 열림 / 닫힘 커널 크기 (0이면 생략) |
| `--min-area` | `800` | 이보다 작은 움직임은 무시 (픽셀²) |
| `--max-distance` | `80` | 같은 객체로 인정할 최대 중심점 이동 거리 (픽셀) |
| `--max-disappeared` | `15` | 이 프레임 수를 넘게 안 보이면 ID 삭제 |
| `--target` | 없음 | 재인식할 타깃 이미지 |
| `--method` | `orb` | 특징점 방식 (`orb` / `sift`) |
| `--headless` | 꺼짐 | 창 없이 끝까지 처리 (로그와 결과 영상만 생성) |
| `--output` | 없음 | 박스, ID, 궤적이 그려진 결과 영상 저장 경로 |

### 실행 결과물 (생성되는 파일)

| 스크립트 | 생성 파일 |
|---|---|
| `main.py` | `logs/tracks_<영상명>.csv` (프레임별 ID, 위치 — ID Switch 수동 측정용), `snapshots/*.png`, `--output` 결과 영상 |
| `make_lighting_video.py` | `videos/<영상명>_light.mp4` |
| `contact_sheet.py` | 지정한 이미지 (프레임 격자) |
| `measure_features.py` | `reports/feature_matching_<method>.txt`, (`--save-conditions`) `figures/feature_conditions_<타깃>.png` |
| `experiments.py` | `reports/experiment_<영상명>_<실험>.txt`, `figures/<영상명>_<실험>_foreground.png`, `figures/<영상명>_<실험>_masks.png` |
| `analyze_tracks.py` | 터미널 출력 (`measurement_log.csv`와 같은 컬럼의 후보 이벤트 목록) |

## 프로젝트 구조

```
A3-2/
├── main.py                # 영상 입출력, 화면 오버레이, 키보드 제어, 추적 로그 기록
├── detector.py            # MotionDetector: 배경 차분, 모폴로지 연산, 윤곽선 면적 필터링
├── tracker.py             # Tracker 클래스: 거리 기반 ID 매칭, 삭제, 이동 경로 저장
├── feature_matcher.py     # ORB/SIFT 특징점 매칭으로 타깃 재인식
├── measure_features.py    # 조건별 특징점 매칭 성능 측정
├── experiments.py         # 배경 학습률 / 모폴로지 커널 실험 (표 + 그래프)
├── analyze_tracks.py      # 추적 로그에서 ID Switch / 추적 실패 후보 찾기
├── contact_sheet.py       # 영상 구간을 프레임 격자 이미지로 (육안 확인, 보고서 근거 그림)
├── make_lighting_video.py # 실제 영상에 조명 급변(밝기 변화) 합성
├── plot_style.py          # 그래프 한글 폰트 설정
├── tests/                 # 단위 테스트
├── targets/               # 특징점 매칭 타깃 이미지 (OpenCV 예제)
├── figures/               # 실험 그래프, 근거 프레임 이미지
└── reports/
    ├── ANALYSIS_REPORT.md # 분석 보고서
    ├── measurement_log.csv # 추적 성능 원본 측정 기록
    └── *.txt              # 실험 스크립트 원본 출력
```

## 제약 사항 준수

* YOLO, SSD, R-CNN 등 딥러닝 객체 탐지 모델, OpenCV `dnn` 모듈, MediaPipe를 사용하지 않습니다.
* `Tracker` 클래스는 별도 파일(`tracker.py`)로 분리되어 있습니다.
