"""
The dummy people recognition of the simulation: the world's people from its objects file, at their model's pose in
Gazebo, and their picture only when the camera shows them (P4f area 7).
"""
import importlib.util
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import yaml
from geometry_msgs.msg import Pose
from sensor_msgs.msg import CameraInfo, Image

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts",
                      "dummy_people_recognition_3d_node.py")
spec = importlib.util.spec_from_file_location("dummy_people_recognition_3d_node", SCRIPT)
node_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(node_module)
Node = node_module.DummyPeopleRecognition3DNode

OBJECTS = [{"id": "person-kitchen", "type": "person_standing", "x": 12.25, "y": 2.2, "z": 0.0, "yaw": 0.0,
            "person": {"posture": "standing", "shirt_colors": ["white"]}},
           {"id": "apple-1", "type": "apple", "x": 1.0, "y": 1.0, "z": 0.8}]


def gazebo_pose(x, y, success=True):
    pose = Pose()
    pose.position.x, pose.position.y, pose.orientation.w = x, y, 1.0
    return SimpleNamespace(success=success, pose=pose)


class TestDummyPeople(unittest.TestCase):
    def setUp(self):
        self.node = Node.__new__(Node)  # without the ROS connections of the constructor
        self.params = {}
        get_param = lambda name, default=None: self.params.get(name, default)  # noqa: E731
        patcher = mock.patch.object(node_module.rospy, "get_param", get_param)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("loginfo", "logwarn_throttle"):
            patcher = mock.patch.object(node_module.rospy, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_world_people_are_the_person_models_of_the_objects_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(OBJECTS, f)
            people = Node._load_world_people(f.name)
        self.assertEqual(["person-kitchen"], [p["id"] for p in people])
        self.assertEqual([], Node._load_world_people("/nonexistent/objects_sdf.yaml"))

    def test_a_person_is_where_gazebo_has_their_model_now(self):
        self.node._modelled_people = [dict(OBJECTS[0]["person"], id="person-kitchen", x=12.25, y=2.2, yaw=0.0)]
        self.node._model_state = mock.Mock(return_value=gazebo_pose(12.43, 2.40))  # C3: the model was pushed
        [person] = self.node._world_people()
        self.assertEqual((12.43, 2.40), (person["x"], person["y"]))
        self.node._model_state.assert_called_once_with(model_name="person-kitchen")
        self.node._model_state.side_effect = node_module.rospy.ServiceException("no Gazebo")
        [person] = self.node._world_people()
        self.assertEqual((12.25, 2.2), (person["x"], person["y"]))  # the objects file's place

    def test_people_without_a_model_can_be_added_and_without_any_people_none(self):
        self.node._modelled_people, self.node._model_state = [], mock.Mock()
        self.assertIsNone(self.node._world_people())  # random people, as before
        self.params["~world_people"] = [{"x": 1.0, "y": 0.0}]
        self.assertEqual([{"x": 1.0, "y": 0.0}], self.node._world_people())

    def test_only_a_person_the_camera_shows_gets_a_picture(self):
        camera = CameraInfo(width=640, height=480, K=[500, 0, 320, 0, 500, 240, 0, 0, 1],
                            P=[500, 0, 320, 0, 0, 500, 240, 0, 0, 0, 1, 0])
        rgb = Image(width=640, height=480)
        level = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
        person = {"posture": "standing", "x": 0.0, "y": 0.0, "z": 3.0}
        seen = Node._fixed_person3d(rgb, person, camera, level)
        self.assertEqual(2, len(seen.body_parts_pose))  # the box's corners, inside the image
        self.assertTrue(all(0 <= p.roi.x_offset <= 640 and 0 <= p.roi.y_offset <= 480 for p in seen.body_parts_pose))
        self.assertEqual([], Node._fixed_person3d(rgb, person).body_parts_pose)  # C5: ~people, not in Gazebo
        # C9: a camera info without calibration (all zeros) gives no picture, not a division by zero
        self.assertEqual([], Node._fixed_person3d(rgb, person, CameraInfo(), level).body_parts_pose)

    def test_a_failing_colour_extractor_can_be_simulated(self):
        person = {"posture": "standing", "shirt_colors": ["white"]}
        self.assertEqual([], Node._fixed_person3d(Image(), person).failed_properties)
        failing = Node._fixed_person3d(Image(), dict(person, shirt_colors=[], failed_properties=["shirt_colors"]))
        self.assertEqual((["shirt_colors"], []), (failing.failed_properties, failing.shirt_colors))

    def test_without_the_transform_of_the_images_time_nobody_is_reported(self):
        # area 11: a stale frame (KNOWN_ISSUES #31) with the latest transform put the people's boxes where the image
        # does not show them; now no people for that frame, said in the log
        self.node._world_frame = "map"
        self.node._tf_buffer = mock.Mock()
        self.node._tf_buffer.lookup_transform.side_effect = node_module.tf2_ros.ExtrapolationException("too old")
        request = SimpleNamespace(image_rgb=Image(), camera_info_depth=CameraInfo())
        self.assertEqual([], self.node._world_people_in_view(request, [{"x": 3.0, "y": 0.0}]))
        self.assertEqual(1, self.node._tf_buffer.lookup_transform.call_count)  # no second try with the latest


if __name__ == "__main__":
    unittest.main()
