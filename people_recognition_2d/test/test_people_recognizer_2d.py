"""
Runs PeopleRecognizer2D and people_recognition_2d_node against fake image_recognition services.

The node calls the recognizer from inside its service callback, so the node tests also prove that
waiting for the dependent services there does not deadlock.
"""

from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from image_recognition_interfaces.msg import (CategoricalDistribution, CategoryProbability, FaceProperties,
                                              Recognition)
from image_recognition_interfaces.srv import GetFaceProperties, Recognize
from people_recognition_2d import PeopleRecognizer2D
from people_recognition_interfaces.srv import RecognizePeople2D
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import RegionOfInterest

GROUP_ID = 1
NODE_SCRIPT = Path(__file__).resolve().parent.parent / 'scripts' / 'people_recognition_2d_node'


def _recognition(label, x, y, probability=0.9, width=10, height=10, group_id=GROUP_ID):
    return Recognition(
        categorical_distribution=CategoricalDistribution(
            probabilities=[CategoryProbability(label=label, probability=probability)],
            unknown_probability=0.1,
        ),
        roi=RegionOfInterest(x_offset=x, y_offset=y, width=width, height=height),
        group_id=group_id,
    )


class FakeImageRecognition:
    """The services PeopleRecognizer2D depends on, with answers a test can change."""

    def __init__(self, node):
        self.faces = [_recognition('alice', 70, 60, width=60, height=80, group_id=0)]
        self.pose_estimation_delay = 0.0
        self.face_properties_count = None  # None: one per face image
        self.colors = ['blue']
        node.create_service(Recognize, 'pose_estimation/recognize', self._pose_estimation)
        node.create_service(Recognize, 'face_recognition/recognize', self._face_recognition)
        node.create_service(GetFaceProperties, 'face_recognition/get_face_properties', self._face_properties)
        node.create_service(Recognize, 'extract_color', self._extract_color)

    def _pose_estimation(self, request, response):
        time.sleep(self.pose_estimation_delay)
        response.recognitions = [
            _recognition('Nose', 100, 100),
            _recognition('LEar', 120, 95),
            _recognition('REar', 80, 95),
            _recognition('Neck', 100, 140),
        ]
        return response

    def _face_recognition(self, request, response):
        response.recognitions = self.faces
        return response

    def _face_properties(self, request, response):
        count = len(request.face_image_array) if self.face_properties_count is None else self.face_properties_count
        response.properties_array = [
            FaceProperties(gender=FaceProperties.FEMALE, gender_confidence=0.8, age=30) for _ in range(count)
        ]
        return response

    def _extract_color(self, request, response):
        if self.colors:
            response.recognitions = [Recognition(categorical_distribution=CategoricalDistribution(
                probabilities=[CategoryProbability(label=color, probability=0.7) for color in self.colors]))]
        return response


@pytest.fixture
def ros():
    rclpy.init()
    fake_node = rclpy.create_node('fake_image_recognition')
    fake = FakeImageRecognition(fake_node)
    fake_executor = SingleThreadedExecutor()
    fake_executor.add_node(fake_node)
    threading.Thread(target=fake_executor.spin, daemon=True).start()

    node = rclpy.create_node('people_recognition_2d_test')
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    yield node, fake

    executor.shutdown()
    fake_executor.shutdown()
    node.destroy_node()
    fake_node.destroy_node()
    rclpy.try_shutdown()


def _recognizer(node, service_timeout=30.0):
    return PeopleRecognizer2D(node,
                              'pose_estimation/recognize',
                              'face_recognition/recognize',
                              'face_recognition/get_face_properties',
                              'extract_color',
                              True,
                              True,
                              service_timeout)


def _image_msg():
    return CvBridge().cv2_to_imgmsg(np.zeros((480, 640, 3), dtype=np.uint8), 'bgr8')


def _load_node_class():
    loader = SourceFileLoader('people_recognition_2d_node', str(NODE_SCRIPT))
    module = module_from_spec(spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module.PeopleRecognition2DNode


@pytest.fixture
def call_node(ros):
    """Ask the real people_recognition_2d_node to recognize the people in an image."""
    _, fake = ros
    started = []

    def call(service_timeout=30.0):
        node = _load_node_class()(parameter_overrides=[Parameter('service_timeout', value=service_timeout)])
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        started.append((node, executor))

        client_node = rclpy.create_node('people_recognition_2d_test_client')
        try:
            client = client_node.create_client(RecognizePeople2D, 'detect_people')
            assert client.wait_for_service(timeout_sec=5.0)
            future = client.call_async(RecognizePeople2D.Request(image=_image_msg()))
            rclpy.spin_until_future_complete(client_node, future, timeout_sec=10.0)
            assert future.done(), 'detect_people did not answer: the node deadlocked'
            return future.result()
        finally:
            client_node.destroy_node()

    yield fake, call

    for node, executor in started:
        executor.shutdown()
        node.destroy_node()


def test_recognize_finds_person_with_properties(ros):
    node, _ = ros
    people, annotated_image, warnings = _recognizer(node).recognize(_image_msg())

    assert len(people) == 1
    person = people[0]
    assert person.name == 'alice'
    assert person.age == 30
    assert person.gender == FaceProperties.FEMALE
    assert person.shirt_colors == ['blue']
    assert {r.categorical_distribution.probabilities[0].label for r in person.body_parts} == {
        'Nose', 'LEar', 'REar', 'Neck'}
    assert annotated_image.shape == (480, 640, 3)
    assert warnings == []


def test_unknown_face_gets_empty_name(ros):
    # ROS 2 refuses None in a string field, ROS 1 accepted it
    node, fake = ros
    fake.faces = []
    people, _, _ = _recognizer(node).recognize(_image_msg())
    assert [p.name for p in people] == ['']


def test_missing_face_properties_is_a_failure_not_fewer_people(ros):
    node, fake = ros
    fake.face_properties_count = 0
    with pytest.raises(RuntimeError, match='properties of 0 faces'):
        _recognizer(node).recognize(_image_msg())


def test_node_answers_success_from_its_service_callback(call_node):
    _, call = call_node
    response = call()

    assert response.success
    assert response.message == ''
    assert [p.name for p in response.people] == ['alice']


def test_node_answers_failure_when_a_service_does_not_answer_in_time(call_node):
    fake, call = call_node
    fake.pose_estimation_delay = 1.0
    response = call(service_timeout=0.2)

    assert not response.success
    assert 'pose_estimation/recognize did not answer within 0.2 seconds' in response.message
    assert list(response.people) == []


def test_node_answers_success_without_shirt_colors_when_colors_fail(call_node):
    fake, call = call_node
    fake.colors = []
    response = call()

    assert response.success
    assert 'shirt colors unavailable' in response.message
    assert [p.shirt_colors for p in response.people] == [[]]
