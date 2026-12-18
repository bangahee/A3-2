"""
main.py
=======
실시간 영상 분석 애플리케이션: 배경 차분으로 움직이는 객체를 감지하고, 고유 ID로 추적하며,
등록된 타깃 물체가 나타나면 "TARGET DETECTED"를 표시합니다.

처리 순서 (매 프레임):
  1. 배경 차분 (MOG2) → 그림자 제거(임계값) → 모폴로지 열림/닫힘으로 노이즈 제거 (detector.py)
  2. 윤곽선 추출 → 면적 필터링 → 바운딩 박스와 중심점 계산 (detector.py)
  3. Tracker로 ID 매칭 → 박스, ID, 이동 경로(궤적) 오버레이
  4. (선택) 특징점 매칭으로 타깃 재인식
  5. FPS, 프레임 번호 표시 / 추적 결과를 CSV로 기록 (ID Switch 수동 측정용)

설정 (우선순위: 명령줄 옵션 > config.json > 코드의 기본값):
  config.json에 입력 경로와 파라미터를 적어 두면 매번 옵션을 입력하지 않아도 됩니다.
  키 이름은 옵션 이름에서 앞의 --를 빼고 -를 _로 바꾼 것입니다 (예: --min-area → min_area).
  다른 설정 파일을 쓰려면 --config my_config.json

키보드:
  q  종료
  s  현재 프레임 저장 (snapshots/)
  p  일시정지 / 재개

사용법:
    python main.py                                   # 웹캠 (0번)
    python main.py --source videos/two_cross.mp4     # 비디오 파일
    python main.py --source videos/light.mp4 --learning-rate 0.001 --show-mask
    python main.py --target targets/target.jpg       # 타깃 재인식 켜기
    python main.py --open-kernel 5 --close-kernel 15  # 모폴로지 커널 크기 변경
    python main.py --source videos/Walk1.mpg --headless --output outputs/Walk1.mp4  # 창 없이 로그/영상 생성
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from detector import MotionDetector
from feature_matcher import FeatureMatcher
from tracker import Tracker

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


DEFAULT_CONFIG = "config.json"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="모션 감지 및 객체 추적")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="설정 파일 경로 (JSON). 기본 config.json이 없으면 코드의 기본값 사용")
    p.add_argument("--source", default="0", help="웹캠 번호(0) 또는 비디오 파일 경로")
    # 배경 차분
    p.add_argument("--learning-rate", type=float, default=-1,
                   help="배경 학습률. -1은 자동(1/min(2×처리한 프레임 수, history)), 0은 학습 안 함, 1은 매 프레임 새로 학습")
    p.add_argument("--history", type=int, default=500, help="MOG2 배경 모델 길이 (프레임)")
    p.add_argument("--var-threshold", type=float, default=16, help="MOG2 전경 판정 임계값")
    p.add_argument("--no-shadows", action="store_true", help="MOG2 그림자 검출 끄기")
    p.add_argument("--open-kernel", type=int, default=3, help="열림 연산 커널 크기 (0이면 생략)")
    p.add_argument("--close-kernel", type=int, default=9, help="닫힘 연산 커널 크기 (0이면 생략)")
    # 객체 감지
    p.add_argument("--min-area", type=int, default=800, help="이보다 작은 윤곽선은 무시 (픽셀²)")
    # 추적
    p.add_argument("--max-distance", type=float, default=80, help="같은 객체로 인정할 최대 이동 거리")
    p.add_argument("--max-disappeared", type=int, default=15, help="이 프레임 수를 넘게 안 보이면 ID 삭제")
    # 특징점 매칭
    p.add_argument("--target", default=None, help="재인식할 타깃 물체 이미지 (생략 시 비활성)")
    p.add_argument("--method", default="orb", choices=["orb", "sift"])
    p.add_argument("--min-matches", type=int, default=15, help="검출로 인정할 최소 inlier 수")
    # 출력
    p.add_argument("--show-mask", action="store_true", help="전경 마스크 창 함께 표시")
    p.add_argument("--log", default=None, help="추적 결과 CSV 경로 (기본: logs/tracks_<영상명>.csv)")
    p.add_argument("--snapshot-dir", default="snapshots")
    p.add_argument("--output", default=None, help="오버레이된 결과 영상을 저장할 경로 (예: outputs/result.mp4)")
    p.add_argument("--headless", action="store_true",
                   help="창 없이 끝까지 처리 (추적 로그와 결과 영상만 생성, 측정 재현용)")
    load_config(p, argv)
    return p.parse_args(argv)


def load_config(parser, argv=None):
    """설정 파일의 값을 옵션 기본값으로 등록합니다. 명령줄에 직접 준 옵션이 항상 우선합니다."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=DEFAULT_CONFIG)
    path = Path(pre.parse_known_args(argv)[0].config)
    if not path.exists():
        if str(path) != DEFAULT_CONFIG:
            parser.error(f"설정 파일을 찾을 수 없습니다: {path}")
        return
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        parser.error(f"설정 파일 형식이 잘못되었습니다 ({path}): {e}")
    config = {k: v for k, v in config.items() if not k.startswith("_")}   # "_설명" 같은 주석 키 무시
    known = {a.dest for a in parser._actions}
    unknown = sorted(set(config) - known)
    if unknown:
        parser.error(f"설정 파일에 알 수 없는 키가 있습니다: {', '.join(unknown)}")
    if "source" in config:
        config["source"] = str(config["source"])   # 0 (웹캠)처럼 숫자로 적어도 동작하도록
    parser.set_defaults(**config)


def open_source(source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {source}")
    return cap


def draw_label(img, text, org, color, scale=0.6, thickness=2):
    """배경 박스가 있는 텍스트를 그립니다 (어떤 배경에서도 읽기 쉽게)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + 2), BLACK, -1)
    cv2.putText(img, text, (x + 2, y - base + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_tracks(frame, tracker, visible):
    for oid, (x, y, w, h) in visible.items():
        trail = tracker.trails.get(oid)
        if trail and len(trail) > 1:
            pts = [(int(px), int(py)) for px, py in trail]
            for a, b in zip(pts, pts[1:]):
                cv2.line(frame, a, b, RED, 2)
        cx, cy = tracker.objects[oid]
        cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
        cv2.circle(frame, (int(cx), int(cy)), 4, RED, -1)
        draw_label(frame, f"ID:{oid}", (x, max(y, 20)), GREEN)


def main(argv=None):
    args = parse_args(argv)
    cap = open_source(args.source)
    detector = MotionDetector(args.learning_rate, args.history, args.var_threshold,
                              not args.no_shadows, args.open_kernel, args.close_kernel, args.min_area)
    tracker = Tracker(args.max_distance, args.max_disappeared)
    matcher = FeatureMatcher(args.target, args.method, min_matches=args.min_matches) if args.target else None

    name = "webcam" if args.source.isdigit() else Path(args.source).stem
    log_path = Path(args.log or f"logs/tracks_{name}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    snap_dir = Path(args.snapshot_dir)

    config_note = args.config if Path(args.config).exists() else "없음 (기본값 사용)"
    print(f"설정 파일: {config_note}")
    print(f"입력: {args.source} | 학습률: {args.learning_rate} | 최소 면적: {args.min_area} | "
          f"최대 거리: {args.max_distance} | 로그: {log_path}")
    if not args.headless:
        print("q: 종료, s: 스냅샷 저장, p: 일시정지")

    out = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, size)

    frame_idx, fps, paused = 0, 0.0, False
    busy_time, snapshots, exit_reason = 0.0, 0, "영상 끝"
    prev_time = time.perf_counter()
    display = None

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "id", "x", "y", "w", "h", "cx", "cy", "target_detected"])

        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                mask, boxes = detector.process(frame)
                visible = tracker.update(boxes)

                display = frame.copy()
                draw_tracks(display, tracker, visible)

                target_found = False
                if matcher is not None:
                    r = matcher.match(frame)
                    target_found = r["detected"]
                    if target_found:
                        cv2.polylines(display, [r["corners"].astype(int)], True, YELLOW, 3)
                        draw_label(display, "TARGET DETECTED", (10, display.shape[0] - 40), YELLOW, 0.9)

                for oid, (x, y, w, h) in visible.items():
                    cx, cy = tracker.objects[oid]
                    writer.writerow([frame_idx, oid, x, y, w, h, f"{cx:.1f}", f"{cy:.1f}", int(target_found)])

                # FPS: 지수 이동 평균으로 화면 숫자가 덜 흔들리게 함
                now = time.perf_counter()
                inst = 1.0 / max(now - prev_time, 1e-6)
                busy_time += now - prev_time
                prev_time = now
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

                draw_label(display, f"FPS: {fps:.1f}", (10, 30), WHITE)
                draw_label(display, f"Frame: {frame_idx}  Objects: {len(visible)}", (10, 60), WHITE)
                draw_label(display, "q: quit  s: snapshot  p: pause", (10, display.shape[0] - 10), WHITE, 0.5, 1)

                if out is not None:
                    out.write(display)
                if args.headless:
                    continue
                if args.show_mask:
                    cv2.imshow("Foreground Mask", mask)

            shown = display.copy()
            if paused:
                draw_label(shown, "PAUSED", (shown.shape[1] - 110, 30), RED)
            cv2.imshow("Motion Tracking", shown)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                exit_reason = "q 키"
                break
            if key == ord("p"):
                paused = not paused
                prev_time = time.perf_counter()   # 재개 직후 FPS가 튀지 않도록
            if key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                path = snap_dir / f"{name}_frame{frame_idx:05d}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), display)
                snapshots += 1
                print(f"스냅샷 저장: {path}")

    cap.release()
    if out is not None:
        out.release()
        print(f"결과 영상 저장: {args.output}")
    if not args.headless:
        cv2.destroyAllWindows()

    summary = {"reason": exit_reason, "frames": frame_idx, "ids": tracker.next_id - 1,
               "avg_fps": frame_idx / busy_time if busy_time > 0 else 0.0, "snapshots": snapshots}
    print(f"정상 종료 ({summary['reason']}): 처리한 프레임 {summary['frames']}개, "
          f"생성된 ID {summary['ids']}개, 평균 FPS {summary['avg_fps']:.1f}, "
          f"스냅샷 {summary['snapshots']}장, 추적 로그 {log_path}")
    return summary


if __name__ == "__main__":
    main()
