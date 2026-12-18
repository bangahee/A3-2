"""
contact_sheet.py
================
영상의 지정한 프레임 구간을 일정 간격으로 뽑아 한 장의 이미지(격자)로 만듭니다.
main.py --output으로 저장한 결과 영상에 사용하면, ID Switch나 추적 실패 후보 구간을
영상을 돌려 보지 않고도 한눈에 확인할 수 있습니다 (보고서의 근거 그림으로도 사용).

사용법:
    python main.py --source videos/EnterExitCrossingPaths1cor.mpg --headless \\
        --output outputs/EnterExitCrossingPaths1cor.mp4
    python contact_sheet.py outputs/EnterExitCrossingPaths1cor.mp4 --start 150 --end 174 --step 6 \\
        --out figures/evidence_crossing1_handover.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description="영상 프레임 격자 이미지 만들기")
    p.add_argument("video", help="비디오 파일 (보통 main.py --output 결과)")
    p.add_argument("--start", type=int, required=True, help="시작 프레임 번호 (1부터)")
    p.add_argument("--end", type=int, required=True, help="끝 프레임 번호")
    p.add_argument("--step", type=int, default=10, help="프레임 간격")
    p.add_argument("--cols", type=int, default=None, help="열 개수 (기본: 한 줄)")
    p.add_argument("--out", required=True, help="저장할 이미지 경로")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.video}")
    tiles, idx = [], 0
    while idx < args.end:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx >= args.start and (idx - args.start) % args.step == 0:
            frame = frame.copy()
            h, w = frame.shape[:2]
            cv2.putText(frame, f"#{idx}", (w - 90, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(cv2.copyMakeBorder(frame, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cap.release()
    if not tiles:
        raise SystemExit("지정한 구간에 프레임이 없습니다.")

    cols = args.cols or len(tiles)
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, np.vstack(rows))
    print(f"저장: {args.out} ({len(rows)}행 x {cols}열)")


if __name__ == "__main__":
    main()
