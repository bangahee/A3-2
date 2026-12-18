"""
feature_matcher.py
==================
미리 등록한 물체 이미지 1장을 영상 프레임에서 찾아내는 특징점 매칭기입니다.

과정:
  1. 타깃 이미지에서 ORB(또는 SIFT) 특징점과 디스크립터를 한 번만 추출
  2. 매 프레임에서 특징점을 추출하고 kNN(k=2) 매칭
  3. Lowe의 비율 테스트(ratio test)로 애매한 매칭을 제거 → "좋은 매칭"
  4. 좋은 매칭이 충분하면 RANSAC 호모그래피로 기하학적으로 일관된 매칭(inlier)만 남김
  5. inlier 수가 min_matches 이상이면 "TARGET DETECTED"

ORB는 이진 디스크립터이므로 해밍 거리(NORM_HAMMING), SIFT는 실수 디스크립터이므로
L2 거리(NORM_L2)를 사용합니다. OpenCV 4.4부터 SIFT는 기본 opencv-python에 포함됩니다.
"""

import cv2
import numpy as np


def create_detector(method="orb", n_features=1000):
    method = method.lower()
    if method == "orb":
        return cv2.ORB_create(nfeatures=n_features), cv2.NORM_HAMMING
    if method == "sift":
        return cv2.SIFT_create(nfeatures=n_features), cv2.NORM_L2
    raise ValueError(f"지원하지 않는 특징점 방식입니다: {method} (orb 또는 sift)")


def to_gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class FeatureMatcher:
    """등록된 타깃 이미지를 프레임에서 찾는 매칭기.

    Args:
        target_path: 타깃 물체 이미지 경로
        method: "orb" 또는 "sift"
        n_features: 추출할 최대 특징점 수
        ratio: Lowe 비율 테스트 임계값 (작을수록 엄격)
        min_matches: 검출로 인정할 최소 inlier 수
    """

    def __init__(self, target_path, method="orb", n_features=1000, ratio=0.75, min_matches=15):
        target = cv2.imread(str(target_path))
        if target is None:
            raise FileNotFoundError(f"타깃 이미지를 읽을 수 없습니다: {target_path}")
        self.target = target
        self.method = method
        self.ratio = ratio
        self.min_matches = min_matches
        self.detector, norm = create_detector(method, n_features)
        self.matcher = cv2.BFMatcher(norm)
        self.target_kp, self.target_des = self.detector.detectAndCompute(to_gray(target), None)

    def match(self, image):
        """이미지에서 타깃을 찾고 결과를 dict로 반환합니다.

        반환 키:
            target_kp: 타깃 이미지 특징점 수
            scene_kp: 입력 이미지 특징점 수
            good: 비율 테스트를 통과한 매칭 수
            inliers: RANSAC 호모그래피 inlier 수 (호모그래피 실패 시 0)
            detected: 검출 여부
            corners: 프레임 위에 투영된 타깃 외곽선 (4, 1, 2) 또는 None
        """
        result = {"target_kp": len(self.target_kp), "scene_kp": 0, "good": 0,
                  "inliers": 0, "detected": False, "corners": None}
        kp, des = self.detector.detectAndCompute(to_gray(image), None)
        result["scene_kp"] = len(kp)
        if des is None or self.target_des is None or len(kp) < 2:
            return result

        good = []
        for pair in self.matcher.knnMatch(self.target_des, des, k=2):
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                good.append(pair[0])
        result["good"] = len(good)
        if len(good) < max(4, self.min_matches):
            return result

        src = np.float32([self.target_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            return result
        result["inliers"] = int(mask.sum())
        if result["inliers"] >= self.min_matches:
            h, w = self.target.shape[:2]
            box = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            result["corners"] = cv2.perspectiveTransform(box, H)
            result["detected"] = True
        return result
