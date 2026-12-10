from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import deploy


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.predict.return_value = np.array([[.3, .7]])
        self.window = deque(maxlen=deploy.WINDOW)
        self.pose = SimpleNamespace(landmark=[
            SimpleNamespace(x=.1, y=.2, z=.3, visibility=1.) for _ in range(33)
        ])

    def test_window_rolls_forward_one_frame_at_a_time(self):
        for index in range(29):
            self.pose.landmark[0].x = index / 100
            self.assertIsNone(deploy.score_window(self.model, self.window, self.pose))
        self.model.predict.assert_not_called()
        self.assertAlmostEqual(deploy.score_window(self.model, self.window, self.pose), .7)
        deploy.score_window(self.model, self.window, self.pose)
        batch = self.model.predict.call_args.args[0]
        self.assertEqual(batch.shape, (1, 30, 132))
        self.assertAlmostEqual(batch[0, 0, 0], .01)

    def test_tracking_gap_discards_old_frames(self):
        for _ in range(29):
            deploy.score_window(self.model, self.window, self.pose)
        self.assertIsNone(deploy.score_window(self.model, self.window, None))
        self.assertIsNone(deploy.score_window(self.model, self.window, self.pose))
        self.assertEqual(len(self.window), 1)
        self.model.predict.assert_not_called()

    def test_panel_sits_outside_camera_frame(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for count, score in [(0, None), (12, None), (30, .2), (30, .9)]:
            rendered = deploy.render(frame, count, score)
            self.assertEqual(rendered.shape, (316, 320, 3))
            self.assertFalse(rendered[76:].any())

    def test_camera_is_released_after_an_error(self):
        with patch.object(deploy.cv2, "VideoCapture") as open_camera, patch.object(deploy.cv2, "destroyAllWindows"):
            camera = open_camera.return_value
            camera.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "camera 0"):
                deploy.run_camera(self.model, Mock())
            camera.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
