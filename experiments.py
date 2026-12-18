"""
experiments.py
==============
배경 모델링 파라미터 실험 스크립트입니다 (보고서 3절). 한 영상을 화면 없이 여러 설정으로
처리하고, 설정별 전경 비율, 검출 수, 생성된 ID 수를 비교합니다.

실험 종류:
  learning-rate  배경 학습률 비교 (예: -1, 0.001, 0.01, 0.1)
  kernel         모폴로지 열림/닫힘 커널 크기 비교 (예: 0x0, 3x9, 5x15, 7x21)

측정 지표:
  평균/최대 전경 비율  화면에서 전경(255)으로 판정된 픽셀 비율. 조명 변화 직후 크게 튐
  평균 검출 수         프레임당 면적 필터를 통과한 객체 수
  생성된 ID 수         Tracker가 만든 ID 개수. 실제 객체 수보다 많을수록 노이즈/끊김이 많음
  회복 프레임          --event-frame(조명 변화 등이 일어난 프레임) 이후 전경 비율이
                      이벤트 직전 수준으로 돌아오기까지 걸린 프레임 수

생성 파일:
  figures/<영상명>_<실험>_foreground.png   설정별 전경 비율 그래프
  figures/<영상명>_<실험>_masks.png        설정별 마스크 비교 (--frames로 지정한 프레임)
  reports/experiment_<영상명>_<실험>.txt  결과 표

사용법:
    python experiments.py --source videos/light_change.mp4 --sweep learning-rate \\
        --values -1 0.001 0.01 0.1 --event-frame 300 --frames 280 320 450
    python experiments.py --source videos/two_cross.mp4 --sweep kernel \\
        --values 0x0 3x9 5x15 7x21 --frames 100 200
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from detector import MotionDetector  # noqa: E402
from plot_style import use_korean_font  # noqa: E402
from tracker import Tracker  # noqa: E402


def parse_kernel(value):
    """'3x9' → (3, 9): 열림 커널 3, 닫힘 커널 9."""
    o, c = value.lower().split("x")
    return int(o), int(c)


def run(source, detector, tracker, snapshot_frames):
    """영상을 끝까지 처리하고 프레임별 지표와 지정 프레임의 마스크를 반환합니다."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {source}")
    fg_ratio, n_det, masks = [], [], {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        mask, boxes = detector.process(frame)
        tracker.update(boxes)
        fg_ratio.append(100.0 * np.count_nonzero(mask) / mask.size)
        n_det.append(len(boxes))
        if idx in snapshot_frames:
            masks[idx] = mask
    cap.release()
    return np.array(fg_ratio), np.array(n_det), masks, tracker.next_id - 1


def recovery_frames(fg, event_frame, window=30, tolerance=1.0):
    """이벤트 이후 전경 비율이 (이벤트 직전 평균 + tolerance%p) 이하로 돌아오기까지의 프레임 수.

    끝까지 돌아오지 않으면 None.
    """
    i = event_frame - 1                       # 프레임 번호(1부터) → 배열 인덱스
    if i <= 0 or i >= len(fg):
        return None
    baseline = fg[max(0, i - window):i].mean()
    for k in range(i, len(fg)):
        if k > i and fg[k] <= baseline + tolerance:
            return k - i
    return None


def main():
    p = argparse.ArgumentParser(description="배경 학습률 / 모폴로지 커널 실험")
    p.add_argument("--source", required=True, help="비디오 파일 경로")
    p.add_argument("--sweep", required=True, choices=["learning-rate", "kernel"])
    p.add_argument("--values", nargs="+", required=True,
                   help="learning-rate: 숫자 목록 / kernel: '열림x닫힘' 목록 (예: 3x9)")
    p.add_argument("--learning-rate", type=float, default=-1, help="kernel 실험 시 고정할 학습률")
    p.add_argument("--open-kernel", type=int, default=3, help="learning-rate 실험 시 고정할 열림 커널")
    p.add_argument("--close-kernel", type=int, default=9, help="learning-rate 실험 시 고정할 닫힘 커널")
    p.add_argument("--min-area", type=int, default=800)
    p.add_argument("--max-distance", type=float, default=80)
    p.add_argument("--max-disappeared", type=int, default=15)
    p.add_argument("--event-frame", type=int, default=None, help="조명 변화 등이 일어난 프레임 번호")
    p.add_argument("--frames", nargs="*", type=int, default=[], help="마스크를 저장할 프레임 번호")
    args = p.parse_args()

    name = Path(args.source).stem
    sweep_key = args.sweep.replace("-", "_")
    configs = []
    for v in args.values:
        if args.sweep == "learning-rate":
            lr = float(v)
            configs.append((f"lr={v}" + (" (자동)" if lr < 0 else ""),
                            dict(learning_rate=lr, open_kernel=args.open_kernel,
                                 close_kernel=args.close_kernel)))
        else:
            o, c = parse_kernel(v)
            configs.append((f"열림 {o} / 닫힘 {c}" if o or c else "모폴로지 없음",
                            dict(learning_rate=args.learning_rate, open_kernel=o, close_kernel=c)))

    results = []
    for label, kw in configs:
        det = MotionDetector(min_area=args.min_area, **kw)
        trk = Tracker(args.max_distance, args.max_disappeared)
        fg, nd, masks, n_ids = run(args.source, det, trk, set(args.frames))
        rec = recovery_frames(fg, args.event_frame) if args.event_frame else None
        results.append((label, fg, nd, masks, n_ids, rec))
        print(f"{label}: 평균 전경 {fg.mean():.2f}%, 생성된 ID {n_ids}개")

    fixed = (f"고정: 열림 {args.open_kernel}, 닫힘 {args.close_kernel}" if args.sweep == "learning-rate"
             else f"고정: 학습률 {args.learning_rate}")
    lines = [
        f"# 실험: {args.sweep} ({name})",
        f"영상: {args.source} ({len(results[0][1])} 프레임) | {fixed} | min_area {args.min_area}",
        "",
        "| 설정 | 평균 전경 비율 | 최대 전경 비율 | 평균 검출 수 | 검출 0개 프레임 | 생성된 ID 수 |"
        + (" 회복 프레임 |" if args.event_frame else ""),
        "|---|---|---|---|---|---|" + ("---|" if args.event_frame else ""),
    ]
    for label, fg, nd, _, n_ids, rec in results:
        row = (f"| {label} | {fg.mean():.2f}% | {fg.max():.2f}% | {nd.mean():.2f} | "
               f"{int((nd == 0).sum())} | {n_ids} |")
        if args.event_frame:
            row += f" {rec if rec is not None else '회복 안 됨'} |"
        lines.append(row)
    if args.event_frame:
        lines.append("")
        lines.append(f"회복 프레임: {args.event_frame}번 프레임 이후 전경 비율이 직전 30프레임 평균 + 1%p 이하로 돌아오기까지의 프레임 수")
    text = "\n".join(lines)

    Path("reports").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    report_path = Path(f"reports/experiment_{name}_{sweep_key}.txt")
    report_path.write_text(text + "\n", encoding="utf-8")

    use_korean_font()
    fig, ax = plt.subplots(figsize=(10, 4))
    for label, fg, *_ in results:
        ax.plot(np.arange(1, len(fg) + 1), fg, label=label, linewidth=1.2)
    if args.event_frame:
        ax.axvline(args.event_frame, color="gray", linestyle="--", label="이벤트")
    ax.set_xlabel("프레임")
    ax.set_ylabel("전경 비율 (%)")
    ax.set_title(f"{args.sweep} 실험: 프레임별 전경 비율 ({name})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fg_path = Path(f"figures/{name}_{sweep_key}_foreground.png")
    fig.savefig(fg_path, dpi=120)
    plt.close(fig)

    saved = [path for path in (report_path, fg_path)]
    frames = [f for f in args.frames if f in results[0][3]]
    if frames:
        fig, axes = plt.subplots(len(results), len(frames), squeeze=False,
                                 figsize=(3.2 * len(frames), 2.2 * len(results)))
        for r, (label, _, _, masks, _, _) in enumerate(results):
            for c, f in enumerate(frames):
                ax = axes[r][c]
                ax.imshow(masks[f], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"프레임 {f}")
                if c == 0:
                    ax.set_ylabel(label)
        fig.tight_layout()
        mask_path = Path(f"figures/{name}_{sweep_key}_masks.png")
        fig.savefig(mask_path, dpi=120)
        plt.close(fig)
        saved.append(mask_path)

    print("\n" + text)
    print("\n저장: " + ", ".join(str(s) for s in saved))


if __name__ == "__main__":
    main()
