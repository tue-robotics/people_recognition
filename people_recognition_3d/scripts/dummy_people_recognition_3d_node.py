#!/usr/bin/env python3

import math
import random

from geometry_msgs.msg import Point, Pose, Quaternion
from people_recognition_interfaces.msg import Person3D
from people_recognition_interfaces.srv import RecognizePeople3D
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import RegionOfInterest


class DummyPeopleRecognition3DNode(Node):
    def __init__(self):
        super().__init__('people_recognition_3d')
        self._prompt = self.declare_parameter('prompt', False).value
        if self._prompt:
            self.get_logger().warning("{} will ask for persons to be 'found'".format(self.get_name()))

        self._counter = 0
        self._recognize_people_3d_srv = self.create_service(RecognizePeople3D,
                                                            'detect_people_3d',
                                                            self._recognize_people_3d_srv)

        self.get_logger().info("PeopleRecognition3DNode initialized")

    def _generate_dummy_person3d(self, rgb, depth, cam_info, name=None):
        person = Person3D()
        person.header = rgb.header
        person.name = name if name else ""  # Empty name makes this person unknwown
        person.age = 20 + self._counter
        person.gender = random.choice([0, 1])
        person.gender_confidence = random.normalvariate(mu=0.75, sigma=0.2)
        person.posture = random.choice(['standing', 'sitting'])
        person.emotion = 'happy'
        colors = ['black', 'orange', 'yellow']
        random.shuffle(colors)
        person.shirt_colors = colors
        person.tags = ['LWaving', 'RWaving'] + random.choice([[], ["is_pointing"]])
        # person.body_parts_pose
        person.position = Point()
        person.face.roi = RegionOfInterest(width=200, height=200)

        xs = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]
        random.shuffle(xs)
        person.position.x = xs.pop()

        zs = [0.5, 1.0, 2.0, 3.0]
        random.shuffle(zs)
        person.position.z = zs.pop()

        # Rotation of pi/2 around z
        person.pointing_pose = Pose(
            position=person.position,
            orientation=Quaternion(z=math.sin(math.pi / 4), w=math.cos(math.pi / 4))
        )

        return person

    def _recognize_people_3d_srv(self, request, response):
        """
        Callback when the RecognizePeople3D service is called

        :param request: RecognizePeople3D.Request (with .image_rgb, .image_depth and
            .camera_info_depth attributes)
        :param response: RecognizePeople3D.Response (with .success, .message and .people attributes)
        :return: the response
        """
        self.get_logger().info("Detecting people in 3D from incoming RGB-D image")
        if self._prompt:
            names_str = input("Please enter the names of the people the robot should see, comma-separated: ")
            names = [name.strip() for name in names_str.split(",")]
        else:
            names = [""] * random.randint(0, 2)  # Randomly insert 0, 1, 2 people without a name

        response.people = [self._generate_dummy_person3d(request.image_rgb,
                                                         request.image_depth,
                                                         request.camera_info_depth,
                                                         name) for name in names]
        response.success = True
        return response


def main():
    rclpy.init()
    try:
        node = DummyPeopleRecognition3DNode()
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
