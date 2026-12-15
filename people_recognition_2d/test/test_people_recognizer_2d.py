"""
Runs PeopleRecognizer2D against fake image_recognition services.

The recognizer is called from inside a service callback, as people_recognition_2d_node does,
so the test also proves that waiting for the dependent services there does not deadlock.
"""

import threading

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
from sensor_msgs.msg import RegionOfInterest

GROUP_ID = 1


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
    """The services PeopleRecognizer2D depends on, with fixed answers."""

    def __init__(self, node):
        self.faces = [_recognition('alice', 70, 60, width=60, height=80, group_id=0)]
        node.create_service(Recognize, 'pose_estimation/recognize', self._pose_estimation)
        node.create_service(Recognize, 'face_recognition/recognize', self._face_recognition)
        node.create_service(GetFaceProperties, 'face_recognition/get_face_properties', self._face_properties)
        node.create_service(Recognize, 'extract_color', self._extract_color)

    @staticmethod
    def _pose_estimation(request, response):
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

    @staticmethod
    def _face_properties(request, response):
        response.properties_array = [
            FaceProperties(gender=FaceProperties.FEMALE, gender_confidence=0.8, age=30)
            for _ in request.face_image_array
        ]
        return response

    @staticmethod
    def _extract_color(request, response):
        response.recognitions = [Recognition(categorical_distribution=CategoricalDistribution(
            probabilities=[CategoryProbability(label='blue', probability=0.7)]))]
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


def _recognizer(node):
    return PeopleRecognizer2D(node,
                              'pose_estimation/recognize',
                              'face_recognition/recognize',
                              'face_recognition/get_face_properties',
                              'extract_color',
                              True,
                              True)


def _image_msg():
    return CvBridge().cv2_to_imgmsg(np.zeros((480, 640, 3), dtype=np.uint8), 'bgr8')


def test_recognize_finds_person_with_properties(ros):
    node, _ = ros
    people, annotated_image = _recognizer(node).recognize(_image_msg())

    assert len(people) == 1
    person = people[0]
    assert person.name == 'alice'
    assert person.age == 30
    assert person.gender == FaceProperties.FEMALE
    assert person.shirt_colors == ['blue']
    assert {r.categorical_distribution.probabilities[0].label for r in person.body_parts} == {
        'Nose', 'LEar', 'REar', 'Neck'}
    assert annotated_image.shape == (480, 640, 3)


def test_recognize_from_service_callback_does_not_deadlock(ros):
    node, _ = ros
    recognizer = _recognizer(node)

    def detect_people(request, response):
        response.people, _ = recognizer.recognize(request.image)
        return response

    node.create_service(RecognizePeople2D, 'detect_people', detect_people)

    client_node = rclpy.create_node('people_recognition_2d_test_client')
    try:
        client = client_node.create_client(RecognizePeople2D, 'detect_people')
        assert client.wait_for_service(timeout_sec=5.0)
        future = client.call_async(RecognizePeople2D.Request(image=_image_msg()))
        rclpy.spin_until_future_complete(client_node, future, timeout_sec=10.0)
        assert future.done(), 'detect_people did not answer: the recognizer deadlocked'
        assert [p.name for p in future.result().people] == ['alice']
    finally:
        client_node.destroy_node()


def test_unknown_face_gets_empty_name(ros):
    # ROS 2 refuses None in a string field, ROS 1 accepted it
    node, fake = ros
    fake.faces = []
    people, _ = _recognizer(node).recognize(_image_msg())
    assert [p.name for p in people] == ['']
