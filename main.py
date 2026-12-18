"""
main.py
=======
실시간 영상 분석 애플리케이션: 배경 차분으로 움직이는 객체를 감지하고, 고유 ID로 추적하며,
등록된 타깃 물체가 나타나면 "TARGET DETECTED"를 표시합니다.

처리 순서 (매 프레임):
  1. 배경 차분 (MOG2) → 그림자 제거(임계값) → 모폴로지 열림/닫힘으로 노이즈 제거
  2. 윤곽선 추출 → 면적 필터링 → 바운딩 박스와 중심점 계산
  3. Tracker로 ID 매칭 → 박스, ID, 이동 경로(궤적) 오버레이
  4. (선택) 특징점 매칭으로 타깃 재인식
  5. FPS, 프레임 번호 표시 / 추적 결과를 CSV로 기록 (ID Switch 수동 측정용)

키보드:
  q  종료
  s  현재 프레임 저장 (snapshots/)
  p  일시정지 / 재개

사용법:
    python main.py                                   # 웹캠 (0번)
    python main.py --source videos/two_cross.mp4     # 비디오 파일
    python main.py --source videos/light.mp4 --learning-rate 0.001 --show-mask
    python main.py --target targets/target.jpg       # 타깃 재인식 켜기
"""

import argparse
import csv
import time
from pathlib import Path

import cv2

from feature_matcher import FeatureMatcher
from tracker import Tracker

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def parse_args():
    p = argparse.ArgumentParser(description="모션 감지 및 객체 추적")
    p.add_argument("--source", default="0", help="웹캠 번호(0) 또는 비디오 파일 경로")
    # 배경 차분
    p.add_argument("--learning-rate", type=float, default=-1,
                   help="배경 학습률. -1은 자동(1/history), 0은 학습 안 함, 1은 매 프레임 새로 학습")
    p.add_argument("--history", type=int, default=500, help="MOG2 배경 모델 길이 (프레임)")
    p.add_argument("--var-threshold", type=float, default=16, help="MOG2 전경 판정 임계값")
    p.add_argument("--no-shadows", action="store_true", help="MOG2 그림자 검출 끄기")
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
    return p.parse_args()


def open_source(source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {source}")
    return cap


def foreground_mask(subtractor, frame, learning_rate, kernels):
    """배경 차분 + 그림자 제거 + 모폴로지 연산으로 정리된 이진 전경 마스크를 반환합니다."""
    raw = subtractor.apply(frame, learningRate=learning_rate)
    # MOG2는 전경을 255, 그림자를 127로 표시하므로 그림자를 제거
    _, mask = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
    open_k, close_k = kernels
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)    # 작은 점 노이즈 제거
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)  # 객체 내부 구멍을 메워 한 덩어리로
    return mask


def detect_objects(mask, min_area):
    """전경 마스크에서 면적이 min_area 이상인 윤곽선의 바운딩 박스 목록을 반환합니다."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]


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


def main():
    args = parse_args()
    cap = open_source(args.source)
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=args.history, varThreshold=args.var_threshold, detectShadows=not args.no_shadows)
    kernels = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    tracker = Tracker(args.max_distance, args.max_disappeared)
    matcher = FeatureMatcher(args.target, args.method, min_matches=args.min_matches) if args.target else None

    name = "webcam" if args.source.isdigit() else Path(args.source).stem
    log_path = Path(args.log or f"logs/tracks_{name}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    snap_dir = Path(args.snapshot_dir)

    print(f"입력: {args.source} | 학습률: {args.learning_rate} | 로그: {log_path}")
    print("q: 종료, s: 스냅샷 저장, p: 일시정지")

    frame_idx, fps, paused = 0, 0.0, False
    prev_time = time.perf_counter()
    display = None

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "id", "x", "y", "w", "h", "cx", "cy", "target_detected"])

        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("영상이 끝났습니다.")
                    break
                frame_idx += 1

                mask = foreground_mask(subtractor, frame, args.learning_rate, kernels)
                visible = tracker.update(detect_objects(mask, args.min_area))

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
                prev_time = now
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

                draw_label(display, f"FPS: {fps:.1f}", (10, 30), WHITE)
                draw_label(display, f"Frame: {frame_idx}  Objects: {len(visible)}", (10, 60), WHITE)
                draw_label(display, "q: quit  s: snapshot  p: pause", (10, display.shape[0] - 10), WHITE, 0.5, 1)

                if args.show_mask:
                    cv2.imshow("Foreground Mask", mask)

            shown = display.copy()
            if paused:
                draw_label(shown, "PAUSED", (shown.shape[1] - 110, 30), RED)
            cv2.imshow("Motion Tracking", shown)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = not paused
                prev_time = time.perf_counter()   # 재개 직후 FPS가 튀지 않도록
            if key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                path = snap_dir / f"{name}_frame{frame_idx:05d}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), display)
                print(f"스냅샷 저장: {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
