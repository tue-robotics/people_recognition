"""
The body parts a person passes on (Person3D.body_parts_pose): only the keypoints the recognizer trusts, so that ED's
box around the person is not stretched by a guessed hidden limb.
"""
import unittest

from image_recognition_msgs.msg import CategoricalDistribution, CategoryProbability, Recognition

from people_recognition_3d.people_recognizer_3d import trusted_body_parts


def part(label, probability):
    return Recognition(categorical_distribution=CategoricalDistribution(
        probabilities=[CategoryProbability(label=label, probability=probability)]))


class TestTrustedBodyParts(unittest.TestCase):
    def test_only_the_keypoints_at_or_above_the_threshold(self):
        parts = [part("Nose", 0.9), part("LWrist", 0.1), part("RWrist", 0.5)]
        self.assertEqual(["Nose", "RWrist"],
                         [p.categorical_distribution.probabilities[0].label for p in trusted_body_parts(parts, 0.5)])

    def test_a_keypoint_without_a_probability_is_not_trusted(self):
        self.assertEqual([], trusted_body_parts([Recognition()], 0.5))


if __name__ == "__main__":
    unittest.main()
