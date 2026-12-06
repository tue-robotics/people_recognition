#!/usr/bin/env python

# ROS modules
import math
import os

import rospy
import tf2_ros
import yaml
from tf.transformations import quaternion_from_euler, quaternion_matrix
from visualization_msgs.msg import MarkerArray
import random

# People recognition 3D modules
from people_recognition_msgs.msg import Person3D, People3D
from people_recognition_msgs.srv import RecognizePeople3D, RecognizePeople3DResponse
from geometry_msgs.msg import Point, Pose, Quaternion
from image_recognition_msgs.msg import Recognition
from sensor_msgs.msg import RegionOfInterest

from people_recognition_3d.sim_people import LEVEL_CAMERA_AXES, people_in_view, person_image_points, tan_half_fov, \
    world_axes_in_camera


class DummyPeopleRecognition3DNode:
    def __init__(self, prompt):
        self._recognize_people_3d_srv = rospy.Service('detect_people_3d',
                RecognizePeople3D,
                self._recognize_people_3d_srv)

        self._prompt = prompt
        self._counter = 0

        # People at fixed places in the world (see people_recognition_3d.sim_people)
        self._world_frame = rospy.get_param('~world_frame', 'map')
        self._max_range = rospy.get_param('~max_range', 6.0)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)
        self._load_world_people(rospy.get_param('~world_people_file', ''))

        rospy.loginfo("PeopleRecognition3DNode initialized:")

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

        xs = [-2, -1, -0.5, 0.5, 1, 2]
        random.shuffle(xs)
        person.position.x = xs.pop()

        zs = [0.5, 1, 2, 3]
        random.shuffle(zs)
        person.position.z = zs.pop()

        person.pointing_pose = Pose(
            position=person.position,
            orientation=Quaternion(*quaternion_from_euler(0, 0, math.pi / 2))
        )

        return person

    @staticmethod
    def _fixed_person3d(rgb, spec, camera_info=None, axes=LEVEL_CAMERA_AXES):
        """
        A person from the ~people parameter, the same on every call, so that a test knows who HERO sees.

        Example: {'name': '', 'posture': 'sitting', 'tags': ['LWaving'], 'shirt_colors': ['red'], 'x': 0.5, 'z': 2.0}
        is an unknown person (no name), sitting and raising the left arm, in a red shirt, 2 m in front of the camera
        and 0.5 m to the right in the image.

        With the camera info, the person's body parts are the corners of the box around them in the image (as the
        real detector's keypoints span the person), so that the world model keeps their picture for the VLM.
        """
        person = Person3D()
        person.header = rgb.header
        person.name = spec.get('name', '')
        person.age = spec.get('age', 30)
        person.gender = spec.get('gender', 0)
        person.gender_confidence = 0.9
        person.posture = spec.get('posture', 'standing')
        person.emotion = 'happy'
        person.shirt_colors = list(spec.get('shirt_colors', []))
        person.tags = list(spec.get('tags', []))
        person.position = Point(x=float(spec.get('x', 0.0)), y=float(spec.get('y', 0.0)), z=float(spec.get('z', 2.0)))
        person.face.roi = RegionOfInterest(width=200, height=200)
        person.pointing_pose = Pose(position=person.position,
                                    orientation=Quaternion(*quaternion_from_euler(0, 0, math.pi / 2)))
        if camera_info is not None and camera_info.K[0]:
            k = camera_info.K
            centre = (person.position.x, person.position.y, person.position.z)
            for u, v in person_image_points(spec, centre, axes, k[0], k[4], k[2], k[5]):
                u = int(round(min(max(u, 0), camera_info.width - 1)))
                v = int(round(min(max(v, 0), camera_info.height - 1)))
                person.body_parts_pose.append(Recognition(roi=RegionOfInterest(x_offset=u, y_offset=v)))
        return person

    @staticmethod
    def _load_world_people(path):
        """
        Put the people of the world's file (e.g. hero_bringup/parameters/simulator/worlds/impuls/people.yaml) on
        ~world_people, unless that is set already. A world without the file keeps the random people.
        """
        if not path or not os.path.isfile(path) or rospy.has_param('~world_people'):
            return
        with open(path) as f:
            people = yaml.safe_load(f) or []
        rospy.set_param('~world_people', people)
        rospy.loginfo("{} people at fixed places in the world, from {}".format(len(people), path))

    def _world_people_in_view(self, req, world_people):
        """The people of ~world_people in front of the camera, at their place in the camera frame"""
        frame = req.image_rgb.header.frame_id
        try:
            transform = self._tf_buffer.lookup_transform(frame, self._world_frame, req.image_rgb.header.stamp,
                                                         rospy.Duration(0.5))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            try:
                transform = self._tf_buffer.lookup_transform(frame, self._world_frame, rospy.Time(0))
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
                rospy.logwarn("No transform from {} to {}, so no people: {}".format(self._world_frame, frame, e))
                return []
        q, t = transform.transform.rotation, transform.transform.translation
        rotation = quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
        info = req.camera_info_depth
        seen = people_in_view(world_people, rotation, [t.x, t.y, t.z], tan_half_fov(info.width, info.K[0]),
                              max_range=self._max_range)
        axes = world_axes_in_camera(rotation)
        return [self._fixed_person3d(req.image_rgb, dict(person, x=x, y=y, z=z), info, axes)
                for person, (x, y, z) in seen]

    def _recognize_people_3d_srv(self, req):
        """
        Callback when the RecognizePeople3D service is called

        :param req: RecognizePeople3DRequest (with .image_rgb, .image_depth and
            .camera_info_depth attributes)
        :return: RecognizePeople3DResponse (with a .people attribute)
        """
        # Convert to opencv images
        rospy.loginfo("Detecting people in 3D from incoming RGB-D image")
        # Fixed people, read on every call so that a test can change them while the node runs:
        #   rosparam set <node>/people "[{name: '', posture: sitting, tags: [LWaving], shirt_colors: [red], z: 2.0}]"
        fixed = rospy.get_param('~people', None)
        if fixed is not None:
            return RecognizePeople3DResponse(people=[self._fixed_person3d(req.image_rgb, spec, req.camera_info_depth)
                                                     for spec in fixed])
        # People at fixed places in the world, only while they are in front of the camera:
        #   rosparam set <node>/world_people "[{x: 12.25, y: 2.2, posture: standing, tags: [LWaving]}]"
        world_people = rospy.get_param('~world_people', None)
        if world_people is not None:
            return RecognizePeople3DResponse(people=self._world_people_in_view(req, world_people))

        if self._prompt:
            names_str = raw_input("Please enter the names of the people the robot should see, comma-separated: ")
            names = [name.strip() for name in names_str.split(",")]
        else:
            names = [""] * random.randint(0, 2)  # Randomly insert 0, 1, 2 people without a name

        people3d = [self._generate_dummy_person3d(req.image_rgb,
                                                  req.image_depth,
                                                  req.camera_info_depth,
                                                  name) for name in names]

        return RecognizePeople3DResponse(people=people3d)


if __name__ == '__main__':
    rospy.init_node('people_recognition_3d')
    prompt = rospy.get_param('~prompt', False)
    if prompt:
        rospy.logwarn("{} will ask for persons to be 'found'".format(rospy.get_name()))
    node = DummyPeopleRecognition3DNode(prompt)
    rospy.spin()
