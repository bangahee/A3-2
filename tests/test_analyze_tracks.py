"""
analyze_tracks.py의 ID Switch / 추적 실패 후보 탐지에 대한 단위 테스트입니다.
실행 방법:  python -m unittest discover tests -v
"""

import unittest

from analyze_tracks import find_gaps, find_replacements, find_swaps


def crossing_tracks(swap):
    """A는 오른쪽, B는 왼쪽으로 이동하며 프레임 10에서 만난다. swap=True이면 만난 뒤 ID가 바뀜."""
    a, b = {}, {}
    for f in range(1, 21):
        pa, pb = (10.0 * f, 100.0), (200.0 - 10.0 * f, 100.0)
        if swap and f > 10:
            pa, pb = pb, pa
        a[f], b[f] = pa, pb
    return {1: a, 2: b}


class TestAnalyzeTracks(unittest.TestCase):
    def test_swap_after_crossing_is_detected(self):
        self.assertEqual(len(find_swaps(crossing_tracks(swap=True), near=30, k=5)), 1)

    def test_correct_crossing_is_not_flagged(self):
        self.assertEqual(find_swaps(crossing_tracks(swap=False), near=30, k=5), [])

    def test_gap_of_ten_frames_is_a_failure_candidate(self):
        track = {f: (0.0, 0.0) for f in list(range(1, 6)) + list(range(16, 20))}  # 6~15 미검출
        self.assertEqual(find_gaps({1: track}, min_gap=10), [(6, 15, "ID 1 10프레임 미검출")])
        self.assertEqual(find_gaps({1: track}, min_gap=11), [])

    def test_new_id_near_lost_id_is_a_replacement(self):
        tracks = {1: {f: (50.0, 50.0) for f in range(1, 11)},
                  2: {f: (55.0, 50.0) for f in range(15, 25)}}
        self.assertEqual(len(find_replacements(tracks, near=30, gap=10)), 1)


if __name__ == "__main__":
    unittest.main()
