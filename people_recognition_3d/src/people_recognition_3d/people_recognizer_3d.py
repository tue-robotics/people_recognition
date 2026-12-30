#!/usr/bin/env python3

from collections import namedtuple
import time
from typing import List, Mapping

import image_geometry
import numpy as np
import PyKDL as kdl
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3
from image_recognition_util.image_writer import color_map
from image_recognition_pose_estimation.body_parts import BODY_PART_LINKS
from people_recognition_interfaces.msg import Person3D
from people_recognition_interfaces.srv import RecognizePeople2D
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


def _get_and_wait_for_service(node, srv_name, srv_class, callback_group):
    """
    Function to create a client for a dependent service and wait for it

    :param: node: Node that owns the client
    :param: srv_name: Service name
    :param: srv_class: Service class
    :param: callback_group: Callback group of the client, it must not be the group of the caller
    :return: client that is ready
    """
    client = node.create_client(srv_class, srv_name, callback_group=callback_group)
    node.get_logger().info("Waiting for service {} ...".format(client.srv_name))
    while not client.wait_for_service(timeout_sec=5.0):
        if not rclpy.ok():
            raise RuntimeError("Shutdown while waiting for service {}".format(client.srv_name))
        node.get_logger().info("Still waiting for service {} ...".format(client.srv_name))
    return client


def _get_service_response(node, client, request, timeout_sec):
    """
    Method to get service response with checks

    The node must be spun by a multi-threaded executor, else this call deadlocks.

    :param: node: Node that owns the client
    :param: client: service client
    :param: request: service request
    :param: timeout_sec: how long to wait for the response, in seconds
    :return: response
    :raises RuntimeError: when the service gives no response in time
    """
    response = client.call(request, timeout_sec=timeout_sec)
    if response is None:
        message = "{} did not answer within {} seconds".format(client.srv_name, timeout_sec)
        node.get_logger().warning(message)
        raise RuntimeError(message)
    return response


def _point(xyz):
    """geometry_msgs Point from three numbers; ROS 2 messages only take keyword arguments of type float"""
    return Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))


def _color(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


Joint = namedtuple('Joint', ['group_id', 'name', 'p', 'point'])


def geometry_msg_point_to_kdl_vector(msg):
    return kdl.Vector(msg.x, msg.y, msg.z)


def get_frame_from_vector(x_vector,
                          translation,
                          z_direction=kdl.Vector(0, 0, 1)):
    """
    Function to generate an affine transformation frame given the x_vector, z_direction and
    translation of the frame.

    How this works:
        Any two given vectors form a plane so, x_vector and z_direction can be
        considered as such vectors. Taking vector cross-product of these two
        vectors will give a vector perpendicular to the plane.

        1. First normalize the x_vector to get a unit_x vector.
        2. Take cross product of z_direction and unit_x, the will give the
            y_direction. Normalize y_direction to get the unit_y vector.
        3. Take the cross product between unit_x and unit_y to get unit_z

    :param: x_vector: The x_vector in some coordinate frame.
    :param: origin: The origin of the frame to be created
    :param: z_direction (default kdl.Vector(0, 0, 1)): The direction of z
    :return: frame: KDL frame
    """
    unit_x = x_vector / x_vector.Norm()
    unit_y = (z_direction * unit_x) / (z_direction * unit_x).Norm()
    unit_z = unit_x * unit_y

    rotation = kdl.Rotation(unit_x, unit_y, unit_z)

    return kdl.Frame(rotation, translation)


class Skeleton(object):
    """
    Dictionary of all joints, the following joins could be available:

    Nose
    Neck
    {L, R}{Shoulder, Elbow, Wrist, Hip, Knee, Ankle, Eye, Ear}
    """

    def __init__(self, body_parts: Mapping[str, Joint]):
        """
        Constructor

        :param body_parts: {name: Joint}
        """

        self.body_parts = body_parts

    def filter_body_parts(self, threshold: float):
        """
        Method to remove body parts from a Skeleton object based on the
        maximum length of a link

        :param: threshold: Maximum length of a link
        :return: Skeleton object containing body parts within the threshold
        """
        return_list = set()
        for a, b in BODY_PART_LINKS:
            if a in self.body_parts and b in self.body_parts:
                p1 = self.body_parts[a].point
                p2 = self.body_parts[b].point

                length = (geometry_msg_point_to_kdl_vector(p1) -
                     geometry_msg_point_to_kdl_vector(p2)).Norm()
                if length <= threshold:
                    return_list.add(a)
                    return_list.add(b)

        return self.__class__({
            name: joint
            for name, joint in self.body_parts.items() if name in return_list
        })

    # def __iter__(self):
    #     return self.body_parts.__iter__()
    #
    # def __index__(self, value):
    #     return self.body_parts.__index__(value)
    #
    def __getitem__(self, key):
        return self.body_parts.__getitem__(key)

    def __contains__(self, item):
        return self.body_parts.__contains__(item)

    #
    # def items(self):
    #     return self.body_parts.items()

    def get_links(self):
        """
        :returns [Point], with point pairs for all the links
        """
        for (a, b) in BODY_PART_LINKS:
            if a in self.body_parts and b in self.body_parts:
                yield self.body_parts[a].point
                yield self.body_parts[b].point
            else:
                pass

    def __repr__(self):
        return '%s(%r)' % (self.__class__.__name__, self.body_parts)


class PeopleRecognizer3D(object):
    def __init__(
        self,
        node,
        recognize_people_srv_name: str,
        probability_threshold: float,
        link_threshold: float,
        heuristic: str,
        arm_norm_threshold: float,
        neck_norm_threshold: float,
        waving_threshold: float,
        vert_threshold: float,
        hor_threshold: float,
        padding: int,
        service_timeout: float = 60.0,
    ):
        """
        :param: node: Node used for the service client and logging. It must be spun by a
            multi-threaded executor, because recognize() waits for the service response.
        :param: service_timeout: how long to wait for the 2D people recognition, in seconds. Longer than the
            timeout of the 2D people recognition itself, so that its answer, also a failure, arrives in time.
        """
        self._node = node
        self._service_timeout = service_timeout
        self._logger = node.get_logger()
        # The response must be handled while a callback of the node waits in recognize()
        self._recognize_people_srv = _get_and_wait_for_service(
            node, recognize_people_srv_name, RecognizePeople2D, MutuallyExclusiveCallbackGroup())

        self._bridge = CvBridge()

        # parameters
        self._threshold = probability_threshold
        self._link_threshold = link_threshold
        self._heuristic = heuristic
        self._arm_norm_threshold = arm_norm_threshold
        self._neck_norm_threshold = neck_norm_threshold
        self._waving_threshold = waving_threshold
        self._vert_threshold = vert_threshold
        self._hor_threshold = hor_threshold
        self._padding = padding

        self._logger.info("People recognizer 3D initialized")

    def recognize(self, rgb: Image, depth: Image, camera_info: CameraInfo):
        """
        Recognize the people in an RGB-D image

        :param: rgb: RGB Image msg
        :param: depth: Depth Image_msg
        :param: depth_info: Depth CameraInfo msg
        :return: (people, markers, regions_viz, warnings): warnings lists what was left out of the people,
            e.g. shirt colors when the color extractor failed
        :raises RuntimeError: when the people cannot be recognized, e.g. the 2D people recognition failed
        """
        assert isinstance(rgb, Image)
        assert isinstance(depth, Image)
        assert isinstance(camera_info, CameraInfo)

        self._logger.info('Got recognize service call')
        cam_model = image_geometry.PinholeCameraModel()
        cam_model.fromCameraInfo(camera_info)

        t = time.monotonic()

        recognize_people_response = _get_service_response(
            self._node, self._recognize_people_srv, RecognizePeople2D.Request(image=rgb), self._service_timeout)
        if not recognize_people_response.success:
            raise RuntimeError("{} failed: {}".format(self._recognize_people_srv.srv_name,
                                                      recognize_people_response.message))
        warnings = [recognize_people_response.message] if recognize_people_response.message else []

        people2d = recognize_people_response.people
        self._logger.info('PeopleRecognizer2D took {:f} seconds'.format(time.monotonic() - t))
        self._logger.info('Found {} people'.format(len(people2d)))

        # Max group is the maximum of the group ids assigned to the body parts of people. This may not be
        # consecutive ids as some identified people might be rejected in people recognition 2d
        # Starting value of group_id is 1
        max_group = max(person2d.body_parts[0].group_id for person2d in people2d) if people2d else 0
        self._logger.debug("Creating {} color maps for 3D skeleton visualization".format(max_group + 1))
        cmap = color_map(n=max_group+1, normalized=True)

        markers = MarkerArray()
        delete_all = Marker(action=Marker.DELETEALL)
        delete_all.header.frame_id = rgb.header.frame_id
        markers.markers.append(delete_all)

        cv_depth = self._bridge.imgmsg_to_cv2(depth)
        people3d = []
        depth_image_scaling = 1.0

        if rgb.width != depth.width or rgb.height != depth.height:
            depth_image_scaling = depth.width / rgb.width
            self._logger.debug(
                "RGB and D don't have same dimensions, using scaling factor '{:f}' on ROIs".format(
                    depth_image_scaling))

        regions_viz = np.zeros_like(cv_depth)

        for person2d in people2d:
            i = person2d.body_parts[0].group_id
            color_i = cmap[i, 0], cmap[i, 1], cmap[i, 2]
            joints = self.recognitions_to_joints(person2d.body_parts, cv_depth,
                                                 cam_model, regions_viz,
                                                 depth_image_scaling)

            # visualize joints
            self._logger.debug('found {} objects for group {}'.format(len(joints), i))

            # Skip the person for who has no 3D joints
            if not joints:
                continue

            points = [j.point for j in joints]
            markers.markers.append(
                Marker(header=rgb.header,
                       ns='joints',
                       id=i,
                       type=Marker.SPHERE_LIST,
                       action=Marker.ADD,
                       points=points,
                       scale=Vector3(x=0.07, y=0.07, z=0.07),
                       color=_color(color_i[0], color_i[1], color_i[2])))

            unfiltered_skeleton = Skeleton({j.name: j for j in joints})
            skeleton = unfiltered_skeleton.filter_body_parts(
                self._link_threshold)

            # visualize links
            markers.markers.append(
                Marker(header=rgb.header,
                       ns='links',
                       id=i,
                       type=Marker.LINE_LIST,
                       action=Marker.ADD,
                       points=list(skeleton.get_links()),
                       scale=Vector3(x=0.03),
                       color=_color(color_i[0] * 0.9, color_i[1] * 0.9, color_i[2] * 0.9)))

            # If the skeleton has no body parts do not add the recognition in
            # the list of 3D people
            if any(skeleton.body_parts):
                try:
                    point3d = skeleton['Neck'].point
                except KeyError:
                    x = []
                    y = []
                    z = []
                    for _, joint in skeleton.body_parts.items():
                        x.append(joint.point.x)
                        y.append(joint.point.y)
                        z.append(joint.point.z)

                    point3d = _point((np.average(x), np.average(y), np.average(z)))
            else:
                self._logger.warning(
                    "3D recognition of {} failed as no body parts found".
                    format(person2d.name))
                continue

            # self._logger.info("Skeleton: {}".format(skeleton))

            person3d = Person3D(
                header=rgb.header,
                name=person2d.name,
                age=person2d.age,
                gender=person2d.gender,
                gender_confidence=person2d.gender_confidence,
                posture=person2d.posture,
                emotion=person2d.emotion,
                shirt_colors=person2d.shirt_colors,
                body_parts_pose=person2d.body_parts,
                position=point3d,
                tags=self.get_person_tags(skeleton),
                face=person2d.face
            )

            pointing_pose = self.get_pointing_pose(skeleton)

            if pointing_pose:
                person3d.tags.append("is_pointing")
                person3d.pointing_pose = pointing_pose

#               Commented to reduce number of markers, which causes RVIZ to crash
#                markers.markers.append(
#                    Marker(header=rgb.header,
#                           ns='pointing_pose',
#                           id=i,
#                           type=Marker.ARROW,
#                           action=Marker.ADD,
#                           pose=person3d.pointing_pose,
#                           scale=Vector3(0.5, 0.05, 0.05),
#                           color=ColorRGBA(color_i[0], color_i[1], color_i[2], 1.0)))

#            markers.markers.append(
#                Marker(header=rgb.header,
#                       ns='tags',
#                       text=",".join(person3d.tags),
#                       id=i,
#                       type=Marker.TEXT_VIEW_FACING,
#                       action=Marker.ADD,
#                       pose=Pose(
#                           position=point3d,
#                           orientation=Quaternion(w=1)
#                       ),
#                       scale=Vector3(0.1, 0.1, 0.1),
#                       color=ColorRGBA(r=1, g=1, b=1, a=1)))

            self._logger.info("Found person with tags: {}".format(person3d.tags))
            people3d.append(person3d)

        # After completion of people recognition, the regions_viz matrix is
        # populated with the depth data of all recognized people
        regions_viz = self._bridge.cv2_to_imgmsg(regions_viz)
        regions_viz.header = rgb.header

        self._logger.info("Done. Found {} people, {} markers".format(
            len(people3d), len(markers.markers)))
        return people3d, markers, regions_viz, warnings

    def recognitions_to_joints(self, recognitions, cv_depth, cam_model,
                               regions_viz, scale):
        """
        Method to convert 2D recognitions of body parts to Joint named tuple

        :param: recognitions: List of body part recognitions
        :param: cv_depth: cv2 Depth image
        :param: cam_model: Depth camera model
        :param: regions_viz: numpy array the size of cv_depth to store depth
                values of the ROIs
        :param: scale: Scaling factor of ROIs based on difference in size of RGB
                and D images
        :return: joints: List of joints of type Joint
        """
        joints = []
        joints_with_invalid_3D_roi = []

        for r in recognitions:
            assert len(r.categorical_distribution.probabilities) == 1
            pl = r.categorical_distribution.probabilities[0]
            label = pl.label
            p = pl.probability

            if p < self._threshold:
                continue

            roi = r.roi
            x_min = int((roi.x_offset - self._padding) * scale)
            x_max = int((roi.x_offset + roi.width + self._padding) * scale)
            y_min = int((roi.y_offset - self._padding) * scale)
            y_max = int((roi.y_offset + roi.height + self._padding) * scale)

            if x_min < 0 or y_min < 0 or x_max > cv_depth.shape[
                    1] or y_max > cv_depth.shape[0]:
                continue  # outside of the image
            # self._logger.info('roi=[%d %d %d %d] in %dx%d', x_min, x_max, y_min, y_max, depth.width, depth.height)

            region = cv_depth[y_min:y_max, x_min:x_max]

            # debugging viz
            regions_viz[y_min:y_max, x_min:x_max] = region

            u = (x_min + x_max) // 2
            v = (y_min + y_max) // 2

            ray = np.array(cam_model.projectPixelTo3dRay((u, v)))

            # Create a dummy joint for full nan and correct the position if non
            # nan regions based joints exist
            if np.all(np.isnan(region)):
                joints_with_invalid_3D_roi.append(
                    Joint(r.group_id, label, p, _point(ray)))
                continue

            d = np.nanmedian(region)

            # project to 3d
            point3d = ray * d

            point = _point(point3d)
            joints.append(Joint(r.group_id, label, p, point))

        new_joints = []
        if joints:
            if joints_with_invalid_3D_roi:
                mean_z = np.mean([j.point.z for j in joints])

                for j in joints_with_invalid_3D_roi:
                    j.point.x *= mean_z
                    j.point.y *= mean_z
                    j.point.z *= mean_z

                new_joints = joints + joints_with_invalid_3D_roi

            else:
                new_joints = joints

        return new_joints

    def get_person_tags(self, skeleton: Skeleton) -> List[str]:
        """
        Method to get tags for a skeleton. The possible elements of the tag
        list are:
            1. LWaving/LPointing | RWaving/RPointing
            2. LLaying/LSitting | RLaying/RSitting
            3. LHolding | RHolding
            4. LNotHolding | RNotHolding

        :param: skeleton: The filtered skeleton of a person
        :return: tags: List of tags for the person
        """
        tags = []

        for side in ('L', 'R'):
            if self._heuristic == 'shoulder':
                try:
                    shoulder = skeleton[side + 'Shoulder'].point
                except KeyError:
                    return tags
            else:
                raise ValueError('wrong heuristic')

            try:
                wrist = skeleton[side + 'Wrist'].point
            except KeyError:
                pass
            else:
                if wrist.y < (shoulder.y - self._waving_threshold) and wrist.x < (
                        shoulder.x + self._hor_threshold):
                    tags.append(side + 'Waving')

                elif wrist.x > (shoulder.x + self._hor_threshold):
                    tags.append(side + 'Pointing')

                try:
                    elbow = skeleton[side + 'Elbow'].point
                except KeyError:
                    pass
                else:
                    if shoulder.y < wrist.y < elbow.y:
                        tags.append(side + 'Holding')
                    else:
                        tags.append(side + 'NotHolding')

            try:
                knee = skeleton[side + 'Knee'].point
            except KeyError:
                pass
            else:
                if knee.y < (shoulder.y + self._vert_threshold) and knee.x > (
                        shoulder.x + self._hor_threshold):
                    tags.append(side + 'Laying')

                elif knee.y < (shoulder.y + self._vert_threshold) and knee.x < (
                        shoulder.x + self._hor_threshold):
                    tags.append(side + 'Sitting')

        self._logger.debug(str(tags))
        return tags

    def get_pointing_pose(self, skeleton: Skeleton):
        # We do require the shoulders for pointing calculation
        # if "Neck" not in skeleton or "Nose" not in skeleton:
        #     return None
        #
        # neck = geometry_msg_point_to_kdl_vector(skeleton['Neck'].point)
        # nose = geometry_msg_point_to_kdl_vector(skeleton['Nose'].point)
        # neck_vector = (nose - neck) / (nose - neck).Norm()
        neck_vector = kdl.Vector(0, -1, 0)

        # Check if arms are pointing
        # left_arm_valid = "LWrist" in skeleton and "LElbow" in skeleton and "LShoulder" in skeleton
        # right_arm_valid = "RWrist" in skeleton and "RElbow" in skeleton and "RShoulder" in skeleton
        left_arm_valid = "LElbow" in skeleton and "LShoulder" in skeleton
        right_arm_valid = "RElbow" in skeleton and "RShoulder" in skeleton

        if left_arm_valid:

            left_elbow = geometry_msg_point_to_kdl_vector(
                skeleton['LElbow'].point)
            left_shoulder = geometry_msg_point_to_kdl_vector(
                skeleton['LShoulder'].point)

            left_upper_arm_vector = (left_elbow - left_shoulder) / (
                left_elbow - left_shoulder).Norm()
            left_frame = get_frame_from_vector(left_upper_arm_vector,
                                               left_elbow)

            left_arm_neck_norm = (neck_vector * left_upper_arm_vector).Norm()

            if "LWrist" in skeleton:
                left_wrist = geometry_msg_point_to_kdl_vector(
                    skeleton['LWrist'].point)
                left_lower_arm_vector = (left_wrist - left_elbow) / (
                    left_wrist - left_elbow).Norm()

                left_arm_norm = (left_lower_arm_vector *
                                 left_upper_arm_vector).Norm()

                if left_arm_norm > self._arm_norm_threshold:
                    left_arm_valid = False
                else:
                    left_arm_vector = (left_wrist - left_shoulder) / (
                        left_wrist - left_shoulder).Norm()
                    left_frame = get_frame_from_vector(left_arm_vector,
                                                       left_wrist)

                self._logger.debug("Left arm norm: {:.2f}".format(left_arm_norm))
        else:
            self._logger.debug(
                "Left arm not valid because it does not contain all required body parts"
            )

        if right_arm_valid:

            right_elbow = geometry_msg_point_to_kdl_vector(
                skeleton['RElbow'].point)
            right_shoulder = geometry_msg_point_to_kdl_vector(
                skeleton['RShoulder'].point)

            right_upper_arm_vector = (right_elbow - right_shoulder) / (
                right_elbow - right_shoulder).Norm()
            right_frame = get_frame_from_vector(right_upper_arm_vector,
                                                right_elbow)

            right_arm_neck_norm = (neck_vector * right_upper_arm_vector).Norm()

            if "RWrist" in skeleton:
                right_wrist = geometry_msg_point_to_kdl_vector(
                    skeleton['RWrist'].point)
                right_lower_arm_vector = (right_wrist - right_elbow) / (
                    right_wrist - right_elbow).Norm()

                right_arm_norm = (right_lower_arm_vector *
                                  right_upper_arm_vector).Norm()

                if right_arm_norm > self._arm_norm_threshold:
                    right_arm_valid = False
                else:
                    right_arm_vector = (right_wrist - right_shoulder) / (
                        right_wrist - right_shoulder).Norm()
                    right_frame = get_frame_from_vector(
                        right_arm_vector, right_wrist)

                self._logger.debug("Right arm norm: {:.2f}".format(right_arm_norm))
        else:
            self._logger.debug(
                "Right arm not valid because it does not contain all required body parts"
            )

        self._logger.debug("Arm norm threshold: {:.2f}".format(self._arm_norm_threshold))

        # Constraint based on parralelliness arm and neck
        if left_arm_valid and left_arm_neck_norm < self._neck_norm_threshold:
            self._logger.debug(
                "Rejecting left arm because of neck norm threshold ...")
            left_arm_valid = False
        if right_arm_valid and right_arm_neck_norm < self._neck_norm_threshold:
            self._logger.debug(
                "Rejecting right arm because of neck norm threshold ...")
            right_arm_valid = False

        # Optimize
        if left_arm_valid and right_arm_valid:
            if left_arm_neck_norm > right_arm_neck_norm:
                self._logger.info("Right arm is pointing the most, using this one")
                frame = right_frame
            else:
                self._logger.info("Left arm is pointing the most, using this one")
                frame = left_frame
        # if left_arm_valid and right_arm_valid:
        #     if left_arm_norm > right_arm_norm:
        #         self._logger.info("Right arm is pointing the most, using this one")
        #         frame = right_frame
        #     else:
        #         self._logger.info("Left arm is pointing the most, using this one")
        #         frame = left_frame
        elif left_arm_valid:
            frame = left_frame
        elif right_arm_valid:
            frame = right_frame
        else:
            self._logger.debug("No valid arms found ...")
            return None

        qx, qy, qz, qw = frame.M.GetQuaternion()
        return Pose(position=_point(frame.p),
                    orientation=Quaternion(x=qx, y=qy, z=qz, w=qw))
