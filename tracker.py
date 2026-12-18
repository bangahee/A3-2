"""
tracker.py
==========
중심점 거리 기반 다중 객체 추적기(Tracker)입니다.

동작 순서 (매 프레임):
  1. 이전 프레임 객체들의 중심점과 현재 프레임 검출 결과의 중심점 사이 거리 행렬을 계산
  2. 가장 가까운 쌍부터 차례로 같은 ID로 매칭 (Greedy 매칭, max_distance 이내만 허용)
  3. 매칭되지 않은 검출 → 새 ID 부여
  4. 매칭되지 않은 기존 객체 → 미검출 카운트 증가, max_disappeared 프레임을 넘으면 ID 삭제
  5. 각 객체의 중심점 이동 경로(trail)를 저장

위치(중심점)만 사용하므로, 두 객체가 겹쳤다가 갈라질 때 ID가 뒤바뀔 수 있습니다.
이것이 이 미션에서 관찰하고 분석하려는 "거리 기반 추적의 한계"입니다.
"""

from collections import OrderedDict, deque

import numpy as np


def centroid(box):
    """바운딩 박스 (x, y, w, h)의 중심점 (cx, cy)를 반환합니다."""
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def distance_matrix(prev_points, curr_points):
    """(N, 2)와 (M, 2) 점 집합 사이의 유클리드 거리 행렬 (N, M)을 반환합니다."""
    prev_points = np.asarray(prev_points, dtype=np.float64).reshape(-1, 2)
    curr_points = np.asarray(curr_points, dtype=np.float64).reshape(-1, 2)
    diff = prev_points[:, None, :] - curr_points[None, :, :]
    return np.linalg.norm(diff, axis=2)


def greedy_match(dist, max_distance):
    """거리가 가장 짧은 쌍부터 차례로 매칭합니다.

    반환값: [(이전 객체 인덱스, 현재 검출 인덱스), ...]
    한 번 사용된 행/열은 다시 쓰지 않으며, max_distance보다 먼 쌍은 매칭하지 않습니다.
    """
    pairs = []
    if dist.size == 0:
        return pairs
    used_rows, used_cols = set(), set()
    # 모든 (행, 열) 쌍을 거리 오름차순으로 정렬
    order = np.dstack(np.unravel_index(np.argsort(dist, axis=None), dist.shape))[0]
    for r, c in order:
        if dist[r, c] > max_distance:
            break  # 정렬되어 있으므로 이후 쌍은 모두 더 멀다
        if r in used_rows or c in used_cols:
            continue
        used_rows.add(r)
        used_cols.add(c)
        pairs.append((int(r), int(c)))
    return pairs


class Tracker:
    """중심점 거리로 객체에 고유 ID를 부여하고 유지하는 추적기.

    Args:
        max_distance: 같은 객체로 인정할 최대 중심점 거리 (픽셀). 객체를 "마지막으로 본 위치"부터 잰
            거리이므로, 몇 프레임 동안 안 보였다면 그동안 움직인 거리 전체와 비교됩니다
        max_disappeared: 이 프레임 수를 넘게 연속으로 보이지 않으면 ID 삭제
        trail_length: 화면에 그릴 이동 경로의 최대 점 개수
    """

    def __init__(self, max_distance=80, max_disappeared=15, trail_length=64):
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.trail_length = trail_length

        self.next_id = 1
        self.objects = OrderedDict()   # id -> (cx, cy) 마지막으로 본 중심점
        self.boxes = {}                # id -> (x, y, w, h) 마지막으로 본 바운딩 박스
        self.disappeared = {}          # id -> 연속 미검출 프레임 수
        self.trails = {}               # id -> deque[(cx, cy)]

    # ------------------------------------------------------------------ 내부 관리
    def _register(self, box):
        oid = self.next_id
        self.next_id += 1
        c = centroid(box)
        self.objects[oid] = c
        self.boxes[oid] = box
        self.disappeared[oid] = 0
        self.trails[oid] = deque([c], maxlen=self.trail_length)
        return oid

    def _deregister(self, oid):
        for store in (self.objects, self.boxes, self.disappeared, self.trails):
            store.pop(oid, None)

    def _mark_missing(self, oid):
        self.disappeared[oid] += 1
        if self.disappeared[oid] > self.max_disappeared:
            self._deregister(oid)

    # ------------------------------------------------------------------ 공개 API
    def update(self, detections):
        """현재 프레임의 검출 결과로 추적 상태를 갱신합니다.

        Args:
            detections: [(x, y, w, h), ...] 현재 프레임에서 검출된 바운딩 박스 목록

        Returns:
            {id: (x, y, w, h)} 이번 프레임에서 실제로 검출되어 매칭된 객체들
        """
        detections = [tuple(int(v) for v in box) for box in detections]

        if not detections:
            for oid in list(self.objects):
                self._mark_missing(oid)
            return {}

        visible = {}
        if not self.objects:
            for box in detections:
                oid = self._register(box)
                visible[oid] = box
            return visible

        ids = list(self.objects)
        prev = [self.objects[i] for i in ids]
        curr = [centroid(b) for b in detections]
        dist = distance_matrix(prev, curr)
        pairs = greedy_match(dist, self.max_distance)

        matched_rows, matched_cols = set(), set()
        for r, c in pairs:
            oid = ids[r]
            box = detections[c]
            self.objects[oid] = curr[c]
            self.boxes[oid] = box
            self.disappeared[oid] = 0
            self.trails[oid].append(curr[c])
            visible[oid] = box
            matched_rows.add(r)
            matched_cols.add(c)

        for r, oid in enumerate(ids):
            if r not in matched_rows:
                self._mark_missing(oid)

        for c, box in enumerate(detections):
            if c not in matched_cols:
                oid = self._register(box)
                visible[oid] = box

        return visible
