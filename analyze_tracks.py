"""
analyze_tracks.py
=================
main.py가 남긴 추적 로그(logs/tracks_<영상명>.csv)에서 ID Switch와 추적 실패 "후보"를
자동으로 찾아 줍니다. 최종 판정은 영상을 보며 사람이 확인합니다 (측정 기준은 수동 판정).

찾아 주는 이벤트:
  교차 후 ID 뒤바뀜 의심  두 ID가 가까워졌다가(--near) 멀어질 때, 각자의 이전 이동 방향으로
                         예측한 위치와 비교해 서로 바뀐 쪽이 더 잘 맞으면 후보로 표시
  새 ID로 교체 의심        한 ID가 사라진 직후(--gap 이내) 근처(--near)에서 새 ID가 등장
  미검출 구간             한 ID가 --min-gap 프레임 이상 연속으로 기록되지 않은 구간
                         (측정 기준: 10프레임 이상 미검출 = 추적 실패)

사용법:
    python analyze_tracks.py logs/tracks_two_cross.csv --condition "두 객체 겹침"
    python analyze_tracks.py logs/tracks_two_cross.csv --start 100 --end 400

결과는 reports/measurement_log.csv와 같은 컬럼(영상명, 조건, 프레임 범위, ID Switch 수,
실패 수, 관찰 메모)으로 출력되므로, 영상으로 확인한 뒤 그대로 옮겨 적을 수 있습니다.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_tracks(path, start=None, end=None):
    """{id: {frame: (cx, cy)}} 형태로 로그를 읽습니다."""
    tracks = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            if (start and frame < start) or (end and frame > end):
                continue
            tracks[int(row["id"])][frame] = (float(row["cx"]), float(row["cy"]))
    return dict(tracks)


def predict(track, frame, k):
    """frame 직전 k프레임의 평균 속도로 frame + offset 위치를 예측하는 함수를 반환합니다."""
    past = sorted(f for f in track if frame - k <= f <= frame)
    if len(past) < 2:
        return None
    p0, p1 = np.array(track[past[0]]), np.array(track[past[-1]])
    v = (p1 - p0) / (past[-1] - past[0])
    return lambda target: p1 + v * (target - past[-1])


def find_swaps(tracks, near, k):
    """두 ID가 가까워졌다 멀어진 뒤 서로 바뀐 것으로 보이는 구간을 찾습니다."""
    events = []
    ids = sorted(tracks)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            common = sorted(set(tracks[a]) & set(tracks[b]))
            close = [f for f in common
                     if np.hypot(*np.subtract(tracks[a][f], tracks[b][f])) < near]
            if not close:
                continue
            first, last = close[0], close[-1]
            after = [f for f in common if f > last + k // 2]
            if not after:
                continue
            check = after[min(k, len(after) - 1)]
            pa, pb = predict(tracks[a], first - 1, k), predict(tracks[b], first - 1, k)
            if pa is None or pb is None:
                continue
            ea, eb = pa(check), pb(check)
            qa, qb = np.array(tracks[a][check]), np.array(tracks[b][check])
            keep = np.linalg.norm(ea - qa) + np.linalg.norm(eb - qb)
            swap = np.linalg.norm(ea - qb) + np.linalg.norm(eb - qa)
            if swap < keep:
                events.append((first, check, f"ID {a} ↔ ID {b} 교차 후 뒤바뀜 의심"))
    return events


def find_replacements(tracks, near, gap):
    """한 ID가 사라진 직후 근처에서 새 ID가 등장한 경우 (ID가 끊기고 새로 부여됨)."""
    events = []
    ends = {i: max(t) for i, t in tracks.items()}
    starts = {i: min(t) for i, t in tracks.items()}
    for old, end in ends.items():
        for new, start in starts.items():
            if new == old or not (end < start <= end + gap):
                continue
            if np.hypot(*np.subtract(tracks[old][end], tracks[new][start])) < near:
                events.append((end, start, f"ID {old} 사라진 뒤 ID {new} 등장 (같은 객체의 ID 교체 의심)"))
    return events


def find_gaps(tracks, min_gap):
    """한 ID가 min_gap 프레임 이상 연속으로 기록되지 않은 구간."""
    events = []
    for oid, t in tracks.items():
        frames = sorted(t)
        for f0, f1 in zip(frames, frames[1:]):
            if f1 - f0 - 1 >= min_gap:
                events.append((f0 + 1, f1 - 1, f"ID {oid} {f1 - f0 - 1}프레임 미검출"))
    return events


def main():
    p = argparse.ArgumentParser(description="추적 로그에서 ID Switch / 추적 실패 후보 찾기")
    p.add_argument("log", help="main.py가 만든 logs/tracks_<영상명>.csv")
    p.add_argument("--condition", default="", help="조건 라벨 (예: 두 객체 겹침)")
    p.add_argument("--start", type=int, default=None, help="분석 시작 프레임")
    p.add_argument("--end", type=int, default=None, help="분석 끝 프레임")
    p.add_argument("--near", type=float, default=60, help="가깝다고 볼 중심점 거리 (픽셀)")
    p.add_argument("--k", type=int, default=5, help="방향 예측/확인에 쓰는 프레임 수 (ID Switch 기준 5프레임)")
    p.add_argument("--gap", type=int, default=30, help="ID 교체로 볼 최대 공백 프레임")
    p.add_argument("--min-gap", type=int, default=10, help="추적 실패로 볼 최소 미검출 프레임 (기준 10)")
    args = p.parse_args()

    tracks = load_tracks(args.log, args.start, args.end)
    name = Path(args.log).stem.removeprefix("tracks_")
    if not tracks:
        raise SystemExit("분석할 추적 기록이 없습니다.")

    print(f"# 추적 로그 요약: {args.log}")
    print("\n| ID | 첫 프레임 | 마지막 프레임 | 기록된 프레임 수 |")
    print("|---|---|---|---|")
    for oid in sorted(tracks):
        t = tracks[oid]
        print(f"| {oid} | {min(t)} | {max(t)} | {len(t)} |")

    switches = find_swaps(tracks, args.near, args.k) + find_replacements(tracks, args.near, args.gap)
    gaps = find_gaps(tracks, args.min_gap)

    print("\n# 후보 이벤트 (영상으로 확인 후 measurement_log.csv에 기록)")
    print("영상명,조건,프레임 범위,ID Switch 수,실패 수,관찰 메모")
    for f0, f1, memo in sorted(switches + gaps):
        is_switch = (f0, f1, memo) in switches
        print(f"{name},{args.condition},{f0}-{f1},{int(is_switch)},{int(not is_switch)},{memo}")
    print(f"\n합계: ID Switch 후보 {len(switches)}건, 추적 실패 후보 {len(gaps)}건 (생성된 ID {len(tracks)}개)")


if __name__ == "__main__":
    main()
