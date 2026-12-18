"""
measure_features.py
===================
보고서 2절 "특징점 매칭 성능 측정" 표를 채우기 위한 측정 스크립트입니다.

조건별(정면, 30도 회전, 60도 회전, 30% 가림, 50% 가림) 이미지에서 타깃을 매칭하고
추출된 특징점 수, 매칭된 특징점 수, 매칭률을 표로 출력합니다.

측정 기준:
  추출된 특징점 수 = 조건 이미지에서 추출된 특징점 수
  매칭된 특징점 수 = 비율 테스트를 통과한 매칭 수 (괄호 안은 RANSAC inlier 수)
  매칭률          = 매칭된 특징점 수 / 타깃 이미지 특징점 수 × 100

사용법:
    # 직접 촬영한 사진으로 측정 (권장: 실제 3D 회전과 가림을 반영)
    python measure_features.py --target targets/target.jpg \\
        --images targets/front.jpg targets/rot30.jpg targets/rot60.jpg \\
                 targets/occ30.jpg targets/occ50.jpg

    # 사진이 없을 때: 타깃 이미지를 평면 회전/가림 처리한 합성 이미지로 측정
    python measure_features.py --target targets/target.jpg --synthetic

    # SIFT와 비교
    python measure_features.py --target targets/target.jpg --synthetic --method sift
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from feature_matcher import FeatureMatcher

LABELS = ["정면", "30도 회전", "60도 회전", "30% 가림", "50% 가림"]


def rotate(image, angle):
    """이미지가 잘리지 않도록 캔버스를 키워서 평면 회전합니다."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(image, M, (new_w, new_h), borderValue=(0, 0, 0))


def occlude(image, ratio):
    """이미지 왼쪽부터 너비의 ratio만큼을 검은색으로 가립니다."""
    out = image.copy()
    out[:, : int(image.shape[1] * ratio)] = 0
    return out


def synthetic_conditions(target):
    return [target.copy(), rotate(target, 30), rotate(target, 60),
            occlude(target, 0.3), occlude(target, 0.5)]


def main():
    parser = argparse.ArgumentParser(description="조건별 특징점 매칭 성능 측정")
    parser.add_argument("--target", required=True, help="등록할 타깃 이미지")
    parser.add_argument("--images", nargs=5, metavar="IMG",
                        help="정면, 30도, 60도, 30%% 가림, 50%% 가림 순서의 이미지 5장")
    parser.add_argument("--synthetic", action="store_true", help="합성 이미지로 측정")
    parser.add_argument("--method", default="orb", choices=["orb", "sift"])
    parser.add_argument("--n-features", type=int, default=1000)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--out", default=None,
                        help="결과 저장 경로 (기본: reports/feature_matching_<method>.txt)")
    args = parser.parse_args()

    if not args.images and not args.synthetic:
        parser.error("--images 5장 또는 --synthetic 중 하나를 지정하세요")

    fm = FeatureMatcher(args.target, args.method, args.n_features, args.ratio)
    if args.images:
        images = [cv2.imread(p) for p in args.images]
        for p, img in zip(args.images, images):
            if img is None:
                raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {p}")
        source = "촬영 이미지: " + ", ".join(args.images)
    else:
        images = synthetic_conditions(fm.target)
        source = "합성 이미지 (타깃 이미지를 평면 회전 / 왼쪽부터 검은색으로 가림)"

    lines = [
        f"# 특징점 매칭 성능 ({args.method.upper()}, nfeatures={args.n_features}, ratio={args.ratio})",
        f"타깃: {args.target} (특징점 {fm.match(fm.target)['target_kp']}개)",
        f"입력: {source}",
        "",
        "| 조건 | 추출된 특징점 수 | 매칭된 특징점 수 (inlier) | 매칭률 | 검출 |",
        "|---|---|---|---|---|",
    ]
    for label, img in zip(LABELS, images):
        r = fm.match(img)
        rate = 100.0 * r["good"] / max(r["target_kp"], 1)
        lines.append(f"| {label} | {r['scene_kp']} | {r['good']} ({r['inliers']}) | "
                     f"{rate:.1f}% | {'O' if r['detected'] else 'X'} |")

    text = "\n".join(lines)
    print(text)
    out = Path(args.out or f"reports/feature_matching_{args.method}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
