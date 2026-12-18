"""
detector.py(MOG2 배경 차분)의 학습률 동작을 확인하는 테스트입니다.

보고서 3장의 "자동(-1) 학습률 = 1 / min(2 × 처리한 프레임 수, history)" 설명을 검증합니다.

실행 방법:  python -m unittest discover tests -v
"""

import unittest

import cv2
import numpy as np


def frames(n=80, seed=0):
    """밝기가 천천히 변하고 사각형이 움직이는 잡음 영상 (매 프레임 배경 모델이 달라지도록)."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(n):
        f = np.clip(rng.normal(100 + t, 12, (60, 80, 3)), 0, 255).astype(np.uint8)
        f[20:40, t % 60:t % 60 + 15] = 220
        out.append(f)
    return out


def masks(rate_for_frame, history=40):
    mog = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=16, detectShadows=True)
    return [mog.apply(f, learningRate=rate_for_frame(i)) for i, f in enumerate(frames(), start=1)]


class TestAutoLearningRate(unittest.TestCase):
    def test_auto_rate_equals_one_over_min_2n_history(self):
        auto = masks(lambda n: -1)
        explicit = masks(lambda n: 1.0 / min(2 * n, 40))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(auto, explicit)))

    def test_auto_rate_is_not_fixed_one_over_history(self):
        auto = masks(lambda n: -1)
        fixed = masks(lambda n: 1.0 / 40)
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(auto, fixed)))


if __name__ == "__main__":
    unittest.main()
