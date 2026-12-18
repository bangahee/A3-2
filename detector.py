"""
detector.py
===========
배경 차분 기반 움직임 감지기(MotionDetector)입니다. main.py와 experiments.py가 같은
파이프라인을 사용하도록 분리했습니다.

처리 순서:
  1. MOG2 배경 차분 (learning_rate로 배경 갱신 속도 조절)
  2. 그림자 제거: MOG2는 전경을 255, 그림자를 127로 표시하므로 임계값 200으로 이진화
  3. 모폴로지 열림(open_kernel): 작은 점 노이즈 제거
  4. 모폴로지 닫힘(close_kernel): 객체 내부 구멍을 메워 한 덩어리로 만듦
  5. 윤곽선 추출 → 면적이 min_area 미만이면 무시 → 바운딩 박스 목록 반환

learning_rate:
  -1  자동: 1 / min(2 × 지금까지 처리한 프레임 수, history)
      (처음에는 빠르게 배우고, history/2 프레임 이후 1/history로 고정)
   0  배경을 전혀 갱신하지 않음 (처음 학습한 배경을 계속 사용)
   1  매 프레임 배경을 새로 학습 (직전 프레임과의 차이만 남음)
"""

import cv2


def ellipse_kernel(size):
    """size × size 타원형 구조 요소. size가 0 이하이면 None (해당 연산 생략)."""
    if size <= 0:
        return None
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


class MotionDetector:
    """배경 차분 + 모폴로지 연산 + 윤곽선 면적 필터링으로 움직이는 객체를 찾는 감지기.

    Args:
        learning_rate: 배경 학습률 (-1 자동, 0 학습 안 함, 1 매 프레임 새로 학습)
        history: MOG2 배경 모델 길이 (프레임)
        var_threshold: MOG2 전경 판정 임계값 (클수록 둔감)
        detect_shadows: MOG2 그림자 검출 여부
        open_kernel: 열림 연산 커널 크기 (0이면 생략)
        close_kernel: 닫힘 연산 커널 크기 (0이면 생략)
        min_area: 이보다 작은 윤곽선은 무시 (픽셀²)
    """

    def __init__(self, learning_rate=-1, history=500, var_threshold=16, detect_shadows=True,
                 open_kernel=3, close_kernel=9, min_area=800):
        self.learning_rate = learning_rate
        self.min_area = min_area
        self.open_k = ellipse_kernel(open_kernel)
        self.close_k = ellipse_kernel(close_kernel)
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows)

    def foreground_mask(self, frame):
        """정리된 이진 전경 마스크 (0 또는 255)를 반환합니다."""
        raw = self.subtractor.apply(frame, learningRate=self.learning_rate)
        _, mask = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        if self.open_k is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_k)
        if self.close_k is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_k)
        return mask

    def detect(self, mask):
        """마스크에서 면적이 min_area 이상인 윤곽선의 바운딩 박스 목록을 반환합니다."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= self.min_area]

    def process(self, frame):
        """(마스크, 바운딩 박스 목록)을 반환합니다."""
        mask = self.foreground_mask(frame)
        return mask, self.detect(mask)
