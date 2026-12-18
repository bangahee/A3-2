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

    # 사진이 없을 때: 타깃 이미지를 회전(평면 + 3D 기울임)/가림 처리한 합성 이미지로 측정
    python measure_features.py --target targets/box.png --synthetic --scene targets/box_in_scene.png

    # SIFT와 비교
    python measure_features.py --target targets/box.png --synthetic --method sift

회전 방식:
  평면 회전  이미지를 화면 안에서 돌림 (카메라 축 기준). ORB/SIFT는 주 방향을 계산하므로 강함
  3D 기울임  물체를 세로축 기준으로 돌려 카메라에 비스듬히 보이게 함 (원근 왜곡).
            실제로 물체를 30도/60도 돌려 찍은 상황에 더 가까움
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


def tilt(image, angle):
    """물체(평면)를 세로축 기준으로 angle도 돌린 모습을 원근 투영으로 만듭니다 (3D 기울임).

    카메라가 물체 중심에서 초점거리 f = 이미지 너비만큼 떨어져 있다고 보고, 네 꼭짓점을
    회전 후 투영한 위치로 호모그래피 변환합니다.
    """
    h, w = image.shape[:2]
    f = float(w)
    t = np.deg2rad(angle)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = []
    for x, y in src:
        X, Y = x - w / 2, y - h / 2
        Xr, Zr = X * np.cos(t), X * np.sin(t)          # 세로축(y) 기준 회전
        scale = f / (f + Zr)                           # 멀어진 쪽은 작게 보임
        dst.append([Xr * scale + w / 2, Y * scale + h / 2])
    dst = np.float32(dst)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, H, (w, h), borderValue=(0, 0, 0))


def occlude(image, ratio):
    """이미지 왼쪽부터 너비의 ratio만큼을 검은색으로 가립니다."""
    out = image.copy()
    out[:, : int(image.shape[1] * ratio)] = 0
    return out


def synthetic_conditions(target):
    """(조건 이름, 이미지) 목록. 회전은 평면 회전과 3D 기울임을 모두 측정합니다."""
    return [("정면", target.copy()),
            ("30도 회전 (평면)", rotate(target, 30)),
            ("60도 회전 (평면)", rotate(target, 60)),
            ("30도 회전 (3D 기울임)", tilt(target, 30)),
            ("60도 회전 (3D 기울임)", tilt(target, 60)),
            ("30% 가림", occlude(target, 0.3)),
            ("50% 가림", occlude(target, 0.5))]


def main():
    parser = argparse.ArgumentParser(description="조건별 특징점 매칭 성능 측정")
    parser.add_argument("--target", required=True, help="등록할 타깃 이미지")
    parser.add_argument("--images", nargs=5, metavar="IMG",
                        help="정면, 30도, 60도, 30%% 가림, 50%% 가림 순서의 이미지 5장")
    parser.add_argument("--synthetic", action="store_true", help="합성 이미지로 측정")
    parser.add_argument("--scene", default=None, help="(선택) 타깃이 실제로 찍힌 장면 이미지 → 표에 한 줄 추가")
    parser.add_argument("--save-conditions", action="store_true",
                        help="합성 조건 이미지를 figures/에 한 장으로 저장")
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
        conditions = []
        for label, p in zip(LABELS, args.images):
            img = cv2.imread(p)
            if img is None:
                raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {p}")
            conditions.append((label, img))
        source = "촬영 이미지: " + ", ".join(args.images)
    else:
        conditions = synthetic_conditions(fm.target)
        source = "합성 이미지 (타깃 이미지를 평면 회전 / 3D 기울임 / 왼쪽부터 검은색으로 가림)"
    if args.scene:
        scene = cv2.imread(args.scene)
        if scene is None:
            raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {args.scene}")
        conditions.append((f"실제 장면 ({Path(args.scene).name})", scene))

    lines = [
        f"# 특징점 매칭 성능 ({args.method.upper()}, nfeatures={args.n_features}, ratio={args.ratio})",
        f"타깃: {args.target} (특징점 {fm.match(fm.target)['target_kp']}개)",
        f"입력: {source}",
        "",
        "| 조건 | 추출된 특징점 수 | 매칭된 특징점 수 (inlier) | 매칭률 | 검출 |",
        "|---|---|---|---|---|",
    ]
    for label, img in conditions:
        r = fm.match(img)
        rate = 100.0 * r["good"] / max(r["target_kp"], 1)
        lines.append(f"| {label} | {r['scene_kp']} | {r['good']} ({r['inliers']}) | "
                     f"{rate:.1f}% | {'O' if r['detected'] else 'X'} |")

    if args.synthetic:
        # 가림 결과 해석용: 타깃 특징점 중 가려지지 않은 오른쪽 영역에 있던 비율 (가려진 부분의 특징점은 정상적으로는 매칭될 수 없으므로 대략적인 상한)
        w = fm.target.shape[1]
        lines += ["", "가려지지 않은 영역에 있던 타깃 특징점 (가림 조건 매칭률의 대략적인 상한):"]
        for r in (0.3, 0.5):
            kept = sum(1 for k in fm.target_kp if k.pt[0] >= r * w)
            lines.append(f"* {int(r * 100)}% 가림: {kept} / {len(fm.target_kp)}개 "
                         f"({100.0 * kept / max(len(fm.target_kp), 1):.1f}%)")

    text = "\n".join(lines)
    print(text)
    if args.save_conditions:
        h = 220
        tiles = []
        for label, img in conditions:
            tile = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
            tiles.append(cv2.copyMakeBorder(tile, 0, 0, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        Path("figures").mkdir(exist_ok=True)
        sheet = Path(f"figures/feature_conditions_{Path(args.target).stem}.png")
        cv2.imwrite(str(sheet), np.hstack(tiles))
        print(f"조건 이미지 저장: {sheet}")
    out = Path(args.out or f"reports/feature_matching_{args.method}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
