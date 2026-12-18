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
# 0. 테스트 (Tracker, 배경 학습률, 추적 로그 분석, main.py 전체 실행과 키보드 동작, 설정 파일)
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

### 실행 화면과 실행 기록

아래는 창을 띄운 일반 실행(`--headless` 없이)에서 저장한 화면입니다. 왼쪽 위에 FPS와 프레임 번호, 사람마다 초록색 박스와 ID, 빨간색 이동 궤적, 아래쪽에 키 안내가 표시됩니다.

![실행 화면](figures/demo_screen.jpg)

같은 실행의 터미널 기록([`reports/run_log.txt`](reports/run_log.txt))입니다. 영상 끝까지 오류 없이 처리하고 종료 코드 0으로 끝났습니다.

```
$ python main.py --source videos/EnterExitCrossingPaths2cor.mpg --min-area 300 --output outputs/demo_gui.mp4
설정 파일: config.json
입력: videos/EnterExitCrossingPaths2cor.mpg | 학습률: -1 | 최소 면적: 300 | 최대 거리: 80 | 로그: logs/tracks_EnterExitCrossingPaths2cor.csv
q: 종료, s: 스냅샷 저장, p: 일시정지
결과 영상 저장: outputs/demo_gui.mp4
정상 종료 (영상 끝): 처리한 프레임 485개, 생성된 ID 8개, 평균 FPS 76.0, 스냅샷 0장, 추적 로그 logs/tracks_EnterExitCrossingPaths2cor.csv
(종료 코드: 0)
```

프로그램은 끝날 때마다 `정상 종료 (영상 끝 | q 키)` 줄에 처리한 프레임 수, 생성된 ID 수, 평균 FPS, 저장한 스냅샷 수를 출력합니다.

**자동 테스트로 확인하는 실행 무오류** (`tests/test_main.py`, `python -m unittest discover tests -v`):

* 비디오 파일 입력을 창 없이 끝까지 처리 → 프레임 수, 추적 로그, 결과 영상 확인
* 창과 키 입력을 흉내 내어 `p`(일시정지) → `s`(스냅샷) → `p`(재개) → `q`(종료) 순서로 눌렀을 때, 일시정지 중에는 프레임이 넘어가지 않고 스냅샷 1장이 저장되며 `q`로 정상 종료되는지 확인
* 설정 파일과 명령줄 옵션의 우선순위, 잘못된 설정 키 거부

웹캠 입력은 `python main.py`(또는 `--source 0`)로 실행합니다. 웹캠은 실행 환경마다 다르므로 평가 시 직접 시연합니다.

### 키보드 조작

| 키 | 동작 |
|---|---|
| `q` | 종료 |
| `s` | 현재 프레임을 `snapshots/`에 저장 |
| `p` | 일시정지 / 재개 |

### 설정 변경 방법 (입력 경로, 파라미터)

설정은 세 곳에서 바꿀 수 있으며, **명령줄 옵션 > `config.json` > 코드의 기본값** 순서로 우선합니다.

**1. 설정 파일 [`config.json`](config.json)** — 자주 바꾸는 값은 여기서 수정하면 매번 옵션을 입력하지 않아도 됩니다. 키 이름은 옵션 이름에서 앞의 `--`를 빼고 `-`를 `_`로 바꾼 것입니다 (`--min-area` → `min_area`). `_`로 시작하는 키는 설명용이라 무시되고, 오타 등 알 수 없는 키가 있으면 실행 시 오류로 알려 줍니다.

```json
{
  "source": "videos/EnterExitCrossingPaths2cor.mpg",
  "min_area": 300,
  "learning_rate": 0.01,
  "target": "targets/box.png"
}
```

| 바꾸려는 것 | `config.json` 키 | 명령줄 옵션 |
|---|---|---|
| 입력 (웹캠 번호 또는 영상 파일 경로) | `source` | `--source` |
| 결과 영상 / 추적 로그 / 스냅샷 저장 경로 | `output` / `log` / `snapshot_dir` | `--output` / `--log` / `--snapshot-dir` |
| 배경 학습률, 배경 모델 길이, 전경 임계값, 그림자 검출 | `learning_rate`, `history`, `var_threshold`, `no_shadows` | `--learning-rate` 등 |
| 모폴로지 커널 크기 | `open_kernel`, `close_kernel` | `--open-kernel`, `--close-kernel` |
| 최소 객체 면적 | `min_area` | `--min-area` |
| 추적 거리 / ID 삭제 프레임 | `max_distance`, `max_disappeared` | `--max-distance`, `--max-disappeared` |
| 타깃 이미지, 특징점 방식, 검출 기준 | `target`, `method`, `min_matches` | `--target`, `--method`, `--min-matches` |

다른 설정 파일을 쓰려면 `python main.py --config my_config.json`처럼 지정합니다.

**2. 명령줄 옵션** — 한 번만 바꿔 실행할 때 사용합니다 (아래 "주요 옵션" 표). 예: `python main.py --source videos/Walk1.mpg --min-area 300`

**3. 코드 안의 고정값** — 옵션으로 빼지 않은 값입니다. 보통은 바꿀 필요가 없습니다.

| 값 | 위치 |
|---|---|
| 화면 색상 (박스 초록, 궤적 빨강, 타깃 노랑) | `main.py` 위쪽 `GREEN`, `RED`, `YELLOW` 상수 |
| 화면에 남기는 궤적 길이 (64점) | `tracker.py` `Tracker(trail_length=64)` |
| 그림자 제거 임계값 (200) | `detector.py` `MotionDetector.foreground_mask()` |
| 특징점 비율 테스트 (0.75), 최대 특징점 수 (1000) | `feature_matcher.py` `FeatureMatcher(ratio=0.75, n_features=1000)` |

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--config` | `config.json` | 설정 파일 경로 |
| `--source` | `0` | 웹캠 번호 또는 비디오 파일 경로 |
| `--learning-rate` | `-1` | 배경 학습률 (-1 자동, 0 학습 안 함, 1 매 프레임 새로 학습) |
| `--open-kernel` / `--close-kernel` | `3` / `9` | 모폴로지 열림 / 닫힘 커널 크기 (0이면 생략) |
| `--min-area` | `800` | 이보다 작은 움직임은 무시 (픽셀²) |
| `--max-distance` | `80` | 같은 객체로 인정할 최대 중심점 거리 (픽셀, 마지막으로 본 위치 기준) |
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
├── config.json            # 입력 경로, 파라미터 설정 파일 (명령줄 옵션이 우선)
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
