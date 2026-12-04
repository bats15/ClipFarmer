import unittest
from types import SimpleNamespace

from clipfarmer.render import _largest_face_center


class FaceCenterTests(unittest.TestCase):
    def test_returns_center_of_largest_detected_face(self) -> None:
        detections = [
            SimpleNamespace(
                bounding_box=SimpleNamespace(origin_x=10, origin_y=15, width=20, height=30)
            ),
            SimpleNamespace(
                bounding_box=SimpleNamespace(origin_x=100, origin_y=50, width=80, height=100)
            ),
        ]

        self.assertEqual(_largest_face_center(detections), (140, 100))

    def test_returns_none_when_no_face_is_detected(self) -> None:
        self.assertIsNone(_largest_face_center([]))


if __name__ == "__main__":
    unittest.main()
