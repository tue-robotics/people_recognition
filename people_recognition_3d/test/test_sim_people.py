"""
Which people of a fixed list in the world the simulated camera sees.

The camera is at (0, 0, 1) in the world and looks along the world x axis. The optical frame has x to the right in the
image (world -y), y down (world -z) and z ahead (world x).
"""
import math
import unittest

import numpy as np

from people_recognition_3d.sim_people import DEFAULT_TAN_HALF_FOV, people_in_view, tan_half_fov

# world -> camera: x_cam = -y_world, y_cam = -(z_world - 1), z_cam = x_world
ROTATION = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
TRANSLATION = np.array([0, 1, 0])


def seen(*people, **kwargs):
    return people_in_view(list(people), ROTATION, TRANSLATION, DEFAULT_TAN_HALF_FOV, **kwargs)


class TestPeopleInView(unittest.TestCase):
    def test_a_person_ahead_is_seen_at_their_place_in_the_camera_frame(self):
        person = {'x': 3.0, 'y': 0.5, 'posture': 'standing'}
        [(found, (x, y, z))] = seen(person)
        self.assertIs(person, found)
        self.assertAlmostEqual(-0.5, x)  # to the left of the image: the person is on the world +y side
        self.assertAlmostEqual(0.0, y)   # centre at 1.0 m, the height of the camera
        self.assertAlmostEqual(3.0, z)

    def test_a_person_behind_the_camera_is_not_seen(self):
        self.assertEqual([], seen({'x': -3.0, 'y': 0.0}))

    def test_a_person_outside_the_field_of_view_is_not_seen(self):
        self.assertEqual([], seen({'x': 3.0, 'y': 4.0}))

    def test_a_person_too_far_away_is_not_seen(self):
        self.assertEqual([], seen({'x': 7.0, 'y': 0.0}))
        self.assertEqual(1, len(seen({'x': 7.0, 'y': 0.0}, max_range=8.0)))

    def test_the_centre_height_follows_the_posture(self):
        [(_, (_, y_sitting, _))] = seen({'x': 2.0, 'y': 0.0, 'posture': 'sitting'})
        [(_, (_, y_given, _))] = seen({'x': 2.0, 'y': 0.0, 'height': 1.5})
        self.assertAlmostEqual(0.3, y_sitting)  # 0.7 m: 0.3 m below the camera, so down in the image
        self.assertAlmostEqual(-0.5, y_given)

    def test_the_field_of_view_from_the_camera_info(self):
        self.assertAlmostEqual(math.tan(math.radians(45)), tan_half_fov(640, 320))
        self.assertEqual(DEFAULT_TAN_HALF_FOV, tan_half_fov(0, 0))


if __name__ == '__main__':
    unittest.main()
