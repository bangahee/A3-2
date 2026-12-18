"""
main.py 전체 실행에 대한 통합 테스트입니다 (실행 무오류 확인).

  * 비디오 파일 입력을 창 없이 끝까지 처리하고 추적 로그와 결과 영상이 만들어지는지
  * 키보드 q(종료), s(스냅샷), p(일시정지)가 오류 없이 동작하는지 (창과 키 입력을 흉내 냄)
  * 설정 파일과 명령줄 옵션의 우선순위

실행 방법:  python -m unittest discover tests -v
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import main


def make_video(path, n_frames=40, size=(320, 240)):
    """빈 배경 10프레임 뒤 사각형 하나가 왼쪽에서 오른쪽으로 움직이는 짧은 테스트 영상을 만듭니다.

    처음부터 사각형이 있으면 배경 모델이 사각형을 배경으로 배워 버려서, 사각형이 떠난 자리가
    잔상(ghost)으로 검출됩니다. 그래서 처음 10프레임은 빈 배경으로 둡니다.
    """
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for t in range(n_frames):
        frame = np.full((h, w, 3), 90, np.uint8)
        if t >= 10:
            x = 10 + 6 * (t - 10)
            cv2.rectangle(frame, (x, 90), (x + 40, 170), (30, 200, 30), -1)
        writer.write(frame)
    writer.release()


class TestMainRun(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.video = self.tmp / "moving_box.mp4"
        make_video(self.video)
        # 저장소의 config.json이 아니라 빈 설정을 쓰도록 고정 (테스트가 설정 파일에 영향받지 않게)
        self.config = self.tmp / "config.json"
        self.config.write_text("{}", encoding="utf-8")

    def args(self, *extra):
        return ["--config", str(self.config), "--source", str(self.video),
                "--min-area", "300", "--log", str(self.tmp / "tracks.csv"),
                "--snapshot-dir", str(self.tmp / "snapshots"), *extra]

    def test_file_input_runs_to_the_end_without_window(self):
        out = self.tmp / "result.mp4"
        summary = main.main(self.args("--headless", "--output", str(out)))

        self.assertEqual(summary["reason"], "영상 끝")
        self.assertEqual(summary["frames"], 40)
        self.assertGreater(summary["avg_fps"], 0)
        with open(self.tmp / "tracks.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 20)
        self.assertEqual({r["id"] for r in rows}, {"1"})   # 움직이는 사각형 하나 → ID 하나 유지
        cap = cv2.VideoCapture(str(out))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 40)
        cap.release()

    def test_keyboard_pause_snapshot_quit(self):
        # 프레임 1, 2 → p(일시정지) → 정지 중 대기 → s(스냅샷) → p(재개) → 프레임 4 → 프레임 5에서 q(종료)
        keys = [-1, -1, ord("p"), -1, ord("s"), ord("p"), -1, ord("q")]
        with mock.patch.object(main.cv2, "imshow"), \
                mock.patch.object(main.cv2, "destroyAllWindows"), \
                mock.patch.object(main.cv2, "waitKey", side_effect=keys + [-1] * 100):
            summary = main.main(self.args())

        self.assertEqual(summary["reason"], "q 키")
        self.assertEqual(summary["frames"], 5)            # 일시정지 중에는 새 프레임을 읽지 않음
        self.assertEqual(summary["snapshots"], 1)
        self.assertEqual(len(list((self.tmp / "snapshots").glob("*.png"))), 1)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def write(self, data):
        path = self.tmp / "config.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def test_config_values_become_defaults(self):
        cfg = self.write({"source": 0, "min_area": 123, "max_distance": 50, "_설명": "주석"})
        args = main.parse_args(["--config", cfg])
        self.assertEqual((args.source, args.min_area, args.max_distance), ("0", 123, 50))

    def test_command_line_overrides_config(self):
        cfg = self.write({"min_area": 123, "max_distance": 50})
        args = main.parse_args(["--config", cfg, "--min-area", "999"])
        self.assertEqual((args.min_area, args.max_distance), (999, 50))

    def test_unknown_key_is_rejected(self):
        cfg = self.write({"min_aera": 123})                # 오타
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            main.parse_args(["--config", cfg])

    def test_missing_explicit_config_is_rejected(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            main.parse_args(["--config", str(self.tmp / "nope.json")])


if __name__ == "__main__":
    unittest.main()
