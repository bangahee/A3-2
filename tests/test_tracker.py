"""
Tracker의 ID 부여, 유지, 삭제 규칙에 대한 단위 테스트입니다.
실행 방법:  python -m unittest discover tests -v
"""

import unittest

import numpy as np

from tracker import Tracker, distance_matrix, greedy_match


def box_at(cx, cy, size=20):
    """중심점이 (cx, cy)인 정사각형 바운딩 박스."""
    return (cx - size // 2, cy - size // 2, size, size)


class TestGreedyMatch(unittest.TestCase):
    def test_closest_pairs_are_matched_first(self):
        dist = distance_matrix([(0, 0), (100, 0)], [(98, 0), (3, 0)])
        self.assertEqual(sorted(greedy_match(dist, 50)), [(0, 1), (1, 0)])

    def test_pairs_farther_than_max_distance_are_ignored(self):
        dist = distance_matrix([(0, 0)], [(500, 0)])
        self.assertEqual(greedy_match(dist, 50), [])

    def test_empty_matrix(self):
        self.assertEqual(greedy_match(np.zeros((0, 3)), 50), [])


class TestTracker(unittest.TestCase):
    def test_single_object_keeps_its_id_while_moving(self):
        t = Tracker(max_distance=30)
        ids = [list(t.update([box_at(10 + 10 * i, 50)]))[0] for i in range(20)]
        self.assertEqual(set(ids), {1})
        self.assertEqual(len(t.trails[1]), 20)

    def test_new_object_gets_new_id(self):
        t = Tracker()
        t.update([box_at(10, 10)])
        visible = t.update([box_at(12, 10), box_at(300, 300)])
        self.assertEqual(sorted(visible), [1, 2])

    def test_id_survives_short_gap_and_is_deleted_after_long_gap(self):
        t = Tracker(max_disappeared=3)
        t.update([box_at(10, 10)])
        for _ in range(3):
            t.update([])
        self.assertIn(1, t.objects)          # 3프레임 미검출: 아직 유지
        self.assertEqual(list(t.update([box_at(12, 10)])), [1])
        for _ in range(4):
            t.update([])
        self.assertNotIn(1, t.objects)       # 4프레임 미검출: 삭제
        self.assertEqual(list(t.update([box_at(12, 10)])), [2])


if __name__ == "__main__":
    unittest.main()
