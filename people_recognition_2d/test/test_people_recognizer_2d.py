"""
The 2D people recognizer: what it reports of a person when the colour extractor answers or fails (LLM_PLANNING_DISCUSSION.md
37t: a module that fails says so, so that "not measured" is not taken for "no colours").
"""
import unittest
from unittest import mock

import numpy as np
from cv_bridge import CvBridge
from image_recognition_msgs.msg import CategoricalDistribution, CategoryProbability, Recognition
from image_recognition_msgs.srv import RecognizeResponse
from rospy import ServiceException
from sensor_msgs.msg import RegionOfInterest

from people_recognition_2d.people_recognizer_2d import PeopleRecognizer2D


def service(response=None, error=None):
    """A service proxy that answers response, or raises error"""
    srv = mock.Mock(side_effect=error, return_value=response)
    srv.resolved_name = "/srv"
    return srv


def recognitions(*labels):
    """A recognize response with one recognition whose labels are, most probable first, labels"""
    distribution = CategoricalDistribution(probabilities=[CategoryProbability(label=label, probability=1.0)
                                                          for label in labels])
    return RecognizeResponse(recognitions=[Recognition(categorical_distribution=distribution)])


def nose(x, y, group_id=1):
    """A nose of pose estimation, at pixel (x, y)"""
    return Recognition(categorical_distribution=CategoricalDistribution(
        probabilities=[CategoryProbability(label="Nose", probability=1.0)]),
        roi=RegionOfInterest(x_offset=x, y_offset=y), group_id=group_id)


class TestPeopleRecognizer2D(unittest.TestCase):
    def setUp(self):
        self.recognizer = PeopleRecognizer2D.__new__(PeopleRecognizer2D)  # without waiting for the services
        self.recognizer._bridge = CvBridge()
        self.recognizer._enable_age_gender_detection = False
        self.recognizer._enable_shirt_color_extraction = True
        self.recognizer._pose_estimation_srv = service(RecognizeResponse(recognitions=[nose(320, 120)]))
        self.recognizer._face_recognition_srv = service(RecognizeResponse())
        self.image = np.zeros((480, 640, 3), np.uint8)

    def recognize(self):
        people, _ = self.recognizer.recognize(self.recognizer._bridge.cv2_to_imgmsg(self.image, "bgr8"))
        return people

    def test_the_shirt_colours_of_a_person(self):
        self.recognizer._color_extractor_srv = service(recognitions("red", "black"))
        (person,) = self.recognize()
        self.assertEqual((["red", "black"], []), (person.shirt_colors, person.failed_properties))

    def test_a_colour_extractor_that_fails_reports_the_colours_as_not_measured(self):
        self.recognizer._color_extractor_srv = service(error=ServiceException("no colour extractor"))
        (person,) = self.recognize()
        self.assertEqual(([], ["shirt_colors"]), (person.shirt_colors, person.failed_properties))

    def test_without_colour_extraction_nothing_failed(self):
        self.recognizer._enable_shirt_color_extraction = False
        (person,) = self.recognize()
        self.assertEqual(([], []), (person.shirt_colors, person.failed_properties))


if __name__ == "__main__":
    unittest.main()
