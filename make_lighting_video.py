"""
make_lighting_video.py
======================
실제 영상에 "조명 급변"을 인위적으로 넣은 테스트 영상을 만듭니다 (보고서 1절 조명 변화 조건).

공개 데이터셋에서 내려받을 수 있는 실내 조명 급변 원본 영상을 찾지 못해서, 실제 감시 영상
(CAVIAR)의 지정한 프레임부터 화면 전체 밝기에 배율(gain)을 곱해 조명이 켜지거나 꺼진 상황을
흉내 냅니다. 배율은 다음 이벤트 전까지 유지됩니다.

한계: 실제 조명 변화는 화면 전체에 똑같은 배율로 일어나지 않고(그림자, 반사, 카메라 자동 노출),
이 영상은 순간적인 전역 밝기 변화만 재현합니다. 보고서에는 "합성 조명 변화"로 표기합니다.

사용법:
    python make_lighting_video.py --source videos/EnterExitCrossingPaths2cor.mpg \\
        --events 120:1.6 200:1.0 280:0.6 360:1.0 440:1.6
    # 결과: videos/EnterExitCrossingPaths2cor_light.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_event(text):
    """'120:1.6' → (120, 1.6): 120번 프레임부터 밝기 1.6배."""
    frame, gain = text.split(":")
    return int(frame), float(gain)


def main():
    p = argparse.ArgumentParser(description="실제 영상에 조명 급변(밝기 배율 변화)을 넣은 영상 생성")
    p.add_argument("--source", required=True, help="원본 비디오 파일")
    p.add_argument("--events", nargs="+", required=True, type=parse_event,
                   help="'프레임:배율' 목록 (예: 120:1.6 200:1.0)")
    p.add_argument("--out", default=None, help="출력 경로 (기본: <원본 폴더>/<원본명>_light.mp4)")
    args = p.parse_args()

    src = Path(args.source)
    out_path = Path(args.out) if args.out else src.with_name(f"{src.stem}_light.mp4")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    events = dict(args.events)
    gain, idx = 1.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        gain = events.get(idx, gain)
        if gain != 1.0:
            frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        writer.write(frame)
    cap.release()
    writer.release()

    print(f"저장: {out_path} ({idx} 프레임)")
    for f, g in sorted(events.items()):
        print(f"  {f}번 프레임부터 밝기 x{g}")


if __name__ == "__main__":
    main()
