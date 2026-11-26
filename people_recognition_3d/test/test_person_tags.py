"""
The tags and the posture of a person, from the joints of a skeleton.

The joints are in the camera frame: x to the right in the image, y down, z away from the camera. The person stands 2 m
in front of the camera and faces it, so their left shoulder is on the right of the image (x = +0.2).
"""
import unittest

from geometry_msgs.msg import Point

from people_recognition_3d.people_recognizer_3d import Joint, PeopleRecognizer3D, Skeleton, posture_from_tags


def skeleton(**joints):
    """A skeleton from joint name -> (x, y)"""
    return Skeleton({name: Joint(group_id=0, name=name, p=1.0, point=Point(x=x, y=y, z=2.0))
                     for name, (x, y) in joints.items()})


SHOULDERS = dict(LShoulder=(0.2, 0.0), RShoulder=(-0.2, 0.0))
STANDING_KNEES = dict(LKnee=(0.15, 0.9), RKnee=(-0.15, 0.9))   # 0.9 m below the shoulders
SITTING_KNEES = dict(LKnee=(0.15, 0.4), RKnee=(-0.15, 0.4))    # less than 0.7 m below the shoulders
ARMS_DOWN = dict(LWrist=(0.25, 0.6), RWrist=(-0.25, 0.6))


def recognizer():
    """A recognizer with the thresholds of config/config.yaml, without its ROS connections"""
    r = PeopleRecognizer3D.__new__(PeopleRecognizer3D)
    r._heuristic = "shoulder"
    r._waving_threshold = 0.2
    r._vert_threshold = 0.7
    r._hor_threshold = 0.4
    return r


class TestPersonTags(unittest.TestCase):
    def tags(self, **joints):
        return recognizer().get_person_tags(skeleton(**joints))

    def test_arms_down(self):
        self.assertEqual([], [t for t in self.tags(**SHOULDERS, **ARMS_DOWN) if "Holding" not in t])

    def test_raising_the_left_arm(self):
        tags = self.tags(**SHOULDERS, LWrist=(0.2, -0.4), RWrist=(-0.25, 0.6))
        self.assertIn("LWaving", tags)
        self.assertNotIn("RWaving", tags)

    def test_pointing_to_the_persons_left(self):
        # The left arm stretched to the right of the image: the same per-arm tag as before, plus the direction
        tags = self.tags(**SHOULDERS, LWrist=(0.8, 0.0), RWrist=(-0.25, 0.6))
        self.assertIn("LPointing", tags)
        self.assertIn("PointingLeft", tags)
        self.assertNotIn("PointingRight", tags)

    def test_pointing_to_the_persons_right(self):
        # The right arm stretched to the left of the image: only the direction tag, RPointing keeps its old meaning
        tags = self.tags(**SHOULDERS, LWrist=(0.25, 0.6), RWrist=(-0.8, 0.0))
        self.assertIn("PointingRight", tags)
        self.assertNotIn("RPointing", tags)
        self.assertNotIn("PointingLeft", tags)

    def test_sitting(self):
        tags = self.tags(**SHOULDERS, **ARMS_DOWN, **SITTING_KNEES)
        self.assertIn("LSitting", tags)
        self.assertIn("RSitting", tags)


class TestPosture(unittest.TestCase):
    def posture(self, **joints):
        s = skeleton(**joints)
        return posture_from_tags(recognizer().get_person_tags(s), s)

    def test_standing(self):
        self.assertEqual("standing", self.posture(**SHOULDERS, **ARMS_DOWN, **STANDING_KNEES))

    def test_sitting(self):
        self.assertEqual("sitting", self.posture(**SHOULDERS, **ARMS_DOWN, **SITTING_KNEES))

    def test_lying(self):
        self.assertEqual("lying", posture_from_tags(["LLaying", "RNotHolding"], {}))

    def test_unknown_without_knees(self):
        self.assertEqual("", self.posture(**SHOULDERS, **ARMS_DOWN))


if __name__ == "__main__":
    unittest.main()
