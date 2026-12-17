"""
Which people of a fixed list in the world the simulated camera sees.

The camera is at (0, 0, 1) in the world and looks along the world x axis. The optical frame has x to the right in the
image (world -y), y down (world -z) and z ahead (world x).
"""
import math
import unittest

import numpy as np

from sensor_msgs.msg import CameraInfo

from people_recognition_3d.sim_people import LEVEL_CAMERA_AXES, people_in_view, people_of_world, person_image_box, \
    world_axes_in_camera, _in_front

# world -> camera: x_cam = -y_world, y_cam = -(z_world - 1), z_cam = x_world
ROTATION = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
TRANSLATION = np.array([0, 1, 0])
#: A camera of 640 x 480 pixels with a field of view of 58 x 45 degrees (fx = fy = 320 / tan(29 degrees))
CAMERA = CameraInfo(width=640, height=480, P=[577.3, 0, 320, 0, 0, 577.3, 240, 0, 0, 0, 1, 0])


def seen(*people, camera=CAMERA, **kwargs):
    return people_in_view(list(people), ROTATION, TRANSLATION, camera, **kwargs)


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

    def test_inside_the_image_as_ros_projects_it(self):
        # review r4 P5: the camera's own principal point decides, not the image centre
        person = {'x': 3.0, 'y': -1.65}  # 1.65 m right: u = 320 + 577.3 * 1.65 / 3 = 637.5, just inside
        self.assertEqual(1, len(seen(person)))
        shifted = CameraInfo(width=640, height=480, P=[577.3, 0, 335, 0, 0, 577.3, 240, 0, 0, 0, 1, 0])
        self.assertEqual([], seen(person, camera=shifted))  # u = 652.5: outside

    def test_a_camera_without_calibration_sees_nobody(self):
        self.assertEqual([], seen({'x': 3.0, 'y': 0.0}, camera=CameraInfo()))

    def test_a_person_above_or_below_the_image_is_not_seen(self):
        # C2: only the horizontal field of view was checked; the camera looks level, the person is 2 m higher or lower
        self.assertEqual([], seen({'x': 3.0, 'y': 0.0, 'height': 3.0}))
        self.assertEqual([], seen({'x': 3.0, 'y': 0.0, 'height': -1.0}))


class TestPeopleOfWorld(unittest.TestCase):
    def test_the_person_models_of_the_objects_file(self):
        objects = [{'id': 'person-kitchen', 'type': 'person_standing', 'x': 12.25, 'y': 2.2, 'z': 0.0, 'yaw': -2.38,
                    'person': {'posture': 'standing', 'tags': ['LNotHolding'], 'shirt_colors': ['white']}},
                   {'id': 'apple-1', 'type': 'apple', 'x': 1.0, 'y': 2.0, 'z': 0.8}]
        self.assertEqual([{'id': 'person-kitchen', 'x': 12.25, 'y': 2.2, 'yaw': -2.38, 'posture': 'standing',
                           'tags': ['LNotHolding'], 'shirt_colors': ['white']}], people_of_world(objects))
        self.assertEqual([], people_of_world(None))
        self.assertEqual(1, len(people_of_world(objects[0])))  # an objects file of one entry (review r4 P6)



class TestPersonImageBox(unittest.TestCase):
    """The box the simulated people detector gives a person, for the world model's picture of them (37q, P4d)"""

    CAMERA = CameraInfo(width=640, height=480, P=[500, 0, 320, 0, 0, 500, 240, 0, 0, 0, 1, 0])

    def box(self, person, centre, axes=LEVEL_CAMERA_AXES):
        return person_image_box(person, centre, axes, self.CAMERA, 640, 480)

    def test_a_standing_person_spans_floor_to_head_and_their_width(self):
        person = {'x': 3.0, 'y': 0.0, 'posture': 'standing'}
        [(_, centre)] = seen(person)
        u0, v0, u1, v1 = self.box(person, centre, world_axes_in_camera(ROTATION))
        # 0.6 m wide at 2.7 to 3.3 m; 1.8 m tall from 1 m below the camera (floor) to 0.8 m above it
        self.assertAlmostEqual(320 - 500 * 0.3 / 2.7, u0)
        self.assertAlmostEqual(320 + 500 * 0.3 / 2.7, u1)
        self.assertAlmostEqual(240 - 500 * 0.8 / 2.7, v0)
        self.assertAlmostEqual(240 + 500 * 1.0 / 2.7, v1)

    def test_the_world_axes_seen_from_the_camera(self):
        self.assertEqual(LEVEL_CAMERA_AXES, world_axes_in_camera(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])))

    def test_a_sitting_person_is_lower(self):
        _, top_standing, _, _ = self.box({}, (0.0, 0.0, 3.0))
        _, top_sitting, _, _ = self.box({'posture': 'sitting'}, (0.0, 0.0, 3.0))
        self.assertGreater(top_sitting, top_standing)  # the head is lower: further down in the image

    def test_a_lying_person_is_turned_by_their_yaw(self):
        # C8: 1.8 m along the body, 0.6 m across, not a 1.8 m square
        u0, _, u1, _ = self.box({'posture': 'lying'}, (0.0, 0.0, 4.0))
        u0_turned, _, u1_turned, _ = self.box({'posture': 'lying', 'yaw': math.pi / 2}, (0.0, 0.0, 4.0))
        self.assertGreater(u1 - u0, 2.5 * (u1_turned - u0_turned))  # across the view, then along it

    def test_a_person_right_in_front_of_the_camera_fills_the_image(self):
        """Regression (review C8b): corners nearer than 0.1 m were dropped, so the box shrank to the far side of the
        person; the edges are now cut at 0.1 m, where the person is wider than the image"""
        self.assertEqual((0.0, 0.0, 640.0, 480.0), self.box({}, (0.0, 0.0, 0.35)))

    def test_the_part_in_front_keeps_every_edge_cut_at_the_depth_limit(self):
        """Regression (9b): a cut point computed at 0.1 m can round to just under it and was then dropped; an edge from
        0.5 m behind to 0.65 m in front of the camera is such a case"""
        corners = {(i, j, k): np.array([float(j), float(k), (-0.5, 0.65)[i]]) for i in (0, 1) for j in (0, 1)
                   for k in (0, 1)}
        points = _in_front(corners)
        self.assertEqual(8, len(points))  # the 4 far corners and the 4 edges cut
        self.assertEqual([0.1] * 4, sorted(p[2] for p in points)[:4])

    def test_a_tilted_camera_sees_the_box_of_the_corners_it_projects(self):
        """C9: the camera 1 m above the floor looks 20 degrees down; the box is that of the person's 8 corners projected
        with the full rotation (u = 320 + 500 x / z, v = 240 + 500 y / z)"""
        a = math.radians(20)
        pitch = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        rotation = pitch.dot(ROTATION)
        camera = np.array([0.0, 0.0, 1.0])
        person = {'x': 3.0, 'y': 0.0, 'posture': 'standing'}
        centre = rotation.dot(np.array([3.0, 0.0, 1.0]) - camera)
        corners = [rotation.dot(np.array([3.0 + dx, dy, z]) - camera) for dx in (-0.3, 0.3) for dy in (-0.3, 0.3)
                   for z in (0.0, 1.8)]
        us = [320 + 500 * x / z for x, _, z in corners]
        vs = [240 + 500 * y / z for _, y, z in corners]
        expected = (max(0.0, min(us)), max(0.0, min(vs)), min(640.0, max(us)), min(480.0, max(vs)))
        box = self.box(person, centre, world_axes_in_camera(rotation))
        for got, want in zip(box, expected):
            self.assertAlmostEqual(want, got)
        self.assertLess(box[1], self.box(person, (0.0, 0.0, 3.0))[1] - 50)  # looking down: the person is higher up

    def test_the_box_is_cut_to_the_image_and_none_without_any_part_in_it(self):
        u0, v0, u1, v1 = self.box({}, (0.0, 0.0, 0.6))  # near: larger than the image
        self.assertEqual((0.0, 0.0, 640.0, 480.0), (u0, v0, u1, v1))
        self.assertIsNone(self.box({}, (0.0, 0.0, -2.0)))  # behind the camera
        self.assertIsNone(self.box({}, (0.0, -4.0, 3.0)))  # C2: all of it above the image


if __name__ == '__main__':
    unittest.main()
