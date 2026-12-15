"""
Runs PeopleRecognizer3D against a fake 2D people recognition service and a flat depth image.
"""

import math
import threading

import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from image_recognition_interfaces.msg import CategoricalDistribution, CategoryProbability, Recognition
from people_recognition_3d import PeopleRecognizer3D
from people_recognition_interfaces.msg import Person2D
from people_recognition_interfaces.srv import RecognizePeople2D
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from sensor_msgs.msg import CameraInfo, RegionOfInterest
from visualization_msgs.msg import Marker

WIDTH, HEIGHT = 640, 480
FOCAL_LENGTH = 500.0
DEPTH = 2.0
GROUP_ID = 1

# Pixel centre of each body part of a person standing in front of the camera, pointing to the left
BODY_PARTS = {
    'Nose': (320, 160),
    'Neck': (320, 200),
    'LShoulder': (360, 200),
    'LElbow': (420, 200),
    'LWrist': (480, 200),
    'RShoulder': (280, 200),
    'RElbow': (270, 250),
    'RWrist': (265, 300),
}


def _body_part(label, u, v):
    return Recognition(
        categorical_distribution=CategoricalDistribution(
            probabilities=[CategoryProbability(label=label, probability=0.9)]),
        roi=RegionOfInterest(x_offset=u - 5, y_offset=v - 5, width=10, height=10),
        group_id=GROUP_ID,
    )


def _people_2d(request, response):
    response.people = [Person2D(name='alice', age=30, shirt_colors=['blue'],
                                body_parts=[_body_part(label, u, v) for label, (u, v) in BODY_PARTS.items()])]
    return response


def _camera_info():
    cx, cy = WIDTH / 2, HEIGHT / 2
    return CameraInfo(
        width=WIDTH, height=HEIGHT, distortion_model='plumb_bob', d=[0.0] * 5,
        k=[FOCAL_LENGTH, 0.0, cx, 0.0, FOCAL_LENGTH, cy, 0.0, 0.0, 1.0],
        r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        p=[FOCAL_LENGTH, 0.0, cx, 0.0, 0.0, FOCAL_LENGTH, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
    )


@pytest.fixture
def recognizer():
    rclpy.init()
    fake_node = rclpy.create_node('fake_people_recognition_2d')
    fake_node.create_service(RecognizePeople2D, 'detect_people', _people_2d)
    fake_executor = SingleThreadedExecutor()
    fake_executor.add_node(fake_node)
    threading.Thread(target=fake_executor.spin, daemon=True).start()

    node = rclpy.create_node('people_recognition_3d_test')
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    yield PeopleRecognizer3D(node, 'detect_people', probability_threshold=0.2, link_threshold=0.5,
                             heuristic='shoulder', arm_norm_threshold=0.5, neck_norm_threshold=0.7,
                             waving_threshold=0.2, vert_threshold=0.7, hor_threshold=0.4, padding=5)

    executor.shutdown()
    fake_executor.shutdown()
    node.destroy_node()
    fake_node.destroy_node()
    rclpy.try_shutdown()


def _recognize(recognizer):
    bridge = CvBridge()
    rgb = bridge.cv2_to_imgmsg(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), 'bgr8')
    rgb.header.frame_id = 'camera'
    depth = bridge.cv2_to_imgmsg(np.full((HEIGHT, WIDTH), DEPTH, dtype=np.float32), '32FC1')
    return recognizer.recognize(rgb, depth, _camera_info())


def test_person_is_placed_at_its_neck(recognizer):
    people, _, _ = _recognize(recognizer)

    assert [p.name for p in people] == ['alice']
    person = people[0]
    assert person.header.frame_id == 'camera'
    assert person.position.x == pytest.approx(0.0, abs=0.01)
    assert person.position.y == pytest.approx((200 - HEIGHT / 2) / FOCAL_LENGTH * DEPTH, abs=0.01)
    assert person.position.z == pytest.approx(DEPTH, abs=0.01)
    assert person.shirt_colors == ['blue']


def test_stretched_arm_gives_pointing_pose(recognizer):
    people, _, _ = _recognize(recognizer)

    person = people[0]
    assert 'is_pointing' in person.tags
    q = person.pointing_pose.orientation
    assert math.sqrt(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2) == pytest.approx(1.0)
    assert person.pointing_pose.position.z == pytest.approx(DEPTH, abs=0.01)


def test_markers_and_regions_are_published_data(recognizer):
    _, markers, regions_viz = _recognize(recognizer)

    assert [m.action for m in markers.markers] == [Marker.DELETEALL, Marker.ADD, Marker.ADD]
    assert [m.ns for m in markers.markers[1:]] == ['joints', 'links']
    assert len(markers.markers[1].points) == len(BODY_PARTS)
    assert (regions_viz.width, regions_viz.height) == (WIDTH, HEIGHT)
    assert regions_viz.header.frame_id == 'camera'
