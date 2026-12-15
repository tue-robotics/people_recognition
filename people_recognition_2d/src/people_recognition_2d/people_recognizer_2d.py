# Python modules
import copy
import math
import time

# ROS modules
from cv_bridge import CvBridge
from image_recognition_interfaces.msg import FaceProperties, Recognition
from image_recognition_interfaces.srv import GetFaceProperties, Recognize
# Image recognition repository modules
from image_recognition_util import image_writer
# People recognition repository modules
from people_recognition_interfaces.msg import Person2D
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from sensor_msgs.msg import Image, RegionOfInterest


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


class PeopleRecognizer2D(object):
    def __init__(self, node, pose_estimation_srv_name, face_recognition_srv_name,
                 face_properties_srv_name, color_extractor_srv_name,
                 enable_age_gender_detection, enable_shirt_color_extraction, service_timeout=30.0):
        """
        :param: node: Node used for the service clients and logging. It must be spun by a
            multi-threaded executor, because recognize() waits for service responses.
        :param: service_timeout: how long to wait for each dependent service, in seconds
        """
        self._node = node
        self._service_timeout = service_timeout
        self._logger = node.get_logger()
        # Responses must be handled while a callback of the node waits in recognize()
        self._client_callback_group = MutuallyExclusiveCallbackGroup()

        self._pose_estimation_srv = self._create_client(pose_estimation_srv_name, Recognize)
        self._face_recognition_srv = self._create_client(face_recognition_srv_name, Recognize)

        self._enable_age_gender_detection = enable_age_gender_detection
        self._enable_shirt_color_extraction = enable_shirt_color_extraction

        if self._enable_age_gender_detection:
            self._face_properties_srv = self._create_client(face_properties_srv_name, GetFaceProperties)

        if self._enable_shirt_color_extraction:
            self._color_extractor_srv = self._create_client(color_extractor_srv_name, Recognize)

        self._bridge = CvBridge()

        self._logger.info("People recognizer 2D initialized")

    def _create_client(self, srv_name, srv_class):
        return _get_and_wait_for_service(self._node, srv_name, srv_class, self._client_callback_group)

    def _call(self, client, request):
        return _get_service_response(self._node, client, request, self._service_timeout)

    @staticmethod
    def _get_recognitions_with_label(label, recognitions):
        def _is_label_recognition(recognition):
            for p in recognition.categorical_distribution.probabilities:
                if p.label == label and p.probability > recognition.categorical_distribution.unknown_probability:
                    return True
            return False

        return [r for r in recognitions if _is_label_recognition(r)]

    @staticmethod
    def _get_face_rois_ids_pose_estimation(recognitions):
        """
        Get ROIs of faces from pose estimation using the nose, left ear
        and right ear

        :param: recognitions from pose estimation
        """
        nose_recognitions = PeopleRecognizer2D._get_recognitions_with_label("Nose", recognitions)
        left_ear_recognitions = PeopleRecognizer2D._get_recognitions_with_label("LEar", recognitions)
        right_ear_recognitions = PeopleRecognizer2D._get_recognitions_with_label("REar", recognitions)

        rois = []
        group_ids = []
        for nose_recognition in nose_recognitions:
            # We assume a vertical head here
            left_size = 50
            right_size = 50
            try:
                left_ear_recognition = next(
                    r for r in left_ear_recognitions if r.group_id == nose_recognition.group_id)

                left_size = math.hypot(left_ear_recognition.roi.x_offset - nose_recognition.roi.x_offset,
                                       left_ear_recognition.roi.y_offset - nose_recognition.roi.y_offset)
            except StopIteration:
                pass
            try:
                right_ear_recognition = next(
                    r for r in right_ear_recognitions if r.group_id == nose_recognition.group_id)

                right_size = math.hypot(right_ear_recognition.roi.x_offset - nose_recognition.roi.x_offset,
                                        right_ear_recognition.roi.y_offset - nose_recognition.roi.y_offset)
            except StopIteration:
                pass

            size = left_size + right_size
            width = int(size)
            height = int(math.sqrt(2) * size)

            rois.append(RegionOfInterest(
                x_offset=max(0, int(nose_recognition.roi.x_offset - .5 * width)),
                y_offset=max(0, int(nose_recognition.roi.y_offset - .5 * height)),
                width=width,
                height=height
            ))
            group_ids.append(nose_recognition.group_id)

        return rois, group_ids

    @staticmethod
    def _get_body_parts_pose_estimation(group_id, recognitions):
        """
        Get a list of all bodyparts associated with a particular group ID

        :param: group_id: The group ID of the bodyparts to be fetched
        :param: recognitions: All bodyparts received from pose estimation
        :return: List of body_parts
        """
        return [r for r in recognitions if r.group_id == group_id]

    @staticmethod
    def _get_container_recognition(roi, recognitions, padding_factor=0.1):
        """
        Associate pose estimation ROI with best pose estimation face ROI

        :param: roi: pose estimation face roi
        :param: recognitions: face recognitions
        """
        x = roi.x_offset + .5 * roi.width
        y = roi.y_offset + .5 * roi.height

        def _point_in_roi(x, y, roi):
            return roi.x_offset <= x <= roi.x_offset + roi.width and roi.y_offset <= y <= roi.y_offset + roi.height

        best = None
        if recognitions:
            for r in recognitions:
                if _point_in_roi(x, y, r.roi):
                    if best:
                        avg_x = r.roi.x_offset + .5 * r.roi.width
                        avg_y = r.roi.y_offset + .5 * r.roi.height
                        best_avg_x = best.roi.x_offset + .5 * best.roi.width
                        best_avg_y = best.roi.y_offset + .5 * best.roi.height
                        if math.hypot(avg_x - x, avg_y - y) > math.hypot(best_avg_x - x, best_avg_y - y):
                            continue
                    best = r
        if not best:
            best = Recognition(roi=roi)

        best.roi.x_offset = int(max(0, best.roi.x_offset - padding_factor * best.roi.width))
        best.roi.y_offset = int(max(0, best.roi.y_offset - padding_factor * best.roi.height))
        best.roi.width = int(best.roi.width + best.roi.width * 2 * padding_factor)
        best.roi.height = int(best.roi.height + best.roi.height * 2 * padding_factor)

        return best

    @staticmethod
    def _get_best_label_from_categorical_distribution(c):
        name_probabilities = [p for p in c.probabilities if p.probability > c.unknown_probability]
        if not name_probabilities:
            return None
        return max(c.probabilities, key=lambda p: p.probability)

    @staticmethod
    def _image_from_roi(image, roi):
        # ROI needs to be at least 1 pixel in size
        return image[roi.y_offset:roi.y_offset + max(roi.height, 1),
               roi.x_offset:roi.x_offset + max(roi.width, 1)]

    @staticmethod
    def _get_best_label(recognition):
        best_p = None
        for p in recognition.categorical_distribution.probabilities:
            if p.probability > recognition.categorical_distribution.unknown_probability:
                if best_p and p.probability < best_p.probability:
                    continue
                best_p = p
        if best_p:
            return best_p.label
        else:
            return None

    @staticmethod
    def _face_properties_to_label(face_properties):
        return "{}={} (age={})".format("MALE" if face_properties.gender == FaceProperties.MALE else "FEMALE",
                                       face_properties.gender_confidence,
                                       face_properties.age)

    @staticmethod
    def _shirt_colors_to_label(shirt_colors):
        """
        Convert shirt colors array to label string

        :param: shirt_colors: Array to colors
        :return: string label
        """
        label = " shirt colors:"
        for color in shirt_colors:
            label += " {}".format(color)
        return label

    @staticmethod
    def _shirt_roi_from_face_roi(face_roi, image_shape):
        """
        Given a ROI for a face, shift the ROI to the person's shirt. Assuming the person is upright :/

        :param face_roi: RegionOfInterest
        :param image_shape: tuple of the image shape
        :return: RegionOfInterest
        """
        shirt_roi = copy.deepcopy(face_roi)
        shirt_roi.height = max(face_roi.height, 5)
        shirt_roi.width = max(face_roi.width, 5)
        shirt_roi.y_offset += int(face_roi.height * 1.5)
        shirt_roi.y_offset = min(shirt_roi.y_offset, image_shape[0] - shirt_roi.height)
        return shirt_roi

    def recognize(self, image_msg):
        """
        Recognize the people in an image

        :param: image_msg: RGB image
        :return: (people, annotated cv image, warnings): warnings lists what was left out of the people,
            e.g. shirt colors when the color extractor failed
        :raises RuntimeError: when the people cannot be recognized, e.g. a dependent service did not answer
        """
        assert isinstance(image_msg, Image)
        image = self._bridge.imgmsg_to_cv2(image_msg)

        image_annotations = []
        people = []
        warnings = []

        # Pose estimation and face recognition service calls
        self._logger.info("Starting pose and face recognition...")
        start_recognize = time.time()
        pose_estimation_response = self._call(self._pose_estimation_srv, Recognize.Request(image=image_msg))
        face_recognition_response = self._call(self._face_recognition_srv, Recognize.Request(image=image_msg))
        self._logger.debug("Recognize took {:.4f} seconds".format(time.time() - start_recognize))
        self._logger.info("_get_face_rois_ids_pose_estimation...")

        # Extract face ROIs and their corresponding group ids from recognitions of pose estimation
        pose_estimation_face_rois, pose_estimation_face_group_ids = PeopleRecognizer2D._get_face_rois_ids_pose_estimation(
            pose_estimation_response.recognitions
        )

        body_parts_array = [
            PeopleRecognizer2D._get_body_parts_pose_estimation(group_id, pose_estimation_response.recognitions)
            for group_id in pose_estimation_face_group_ids
        ]

        face_recognitions = [
            PeopleRecognizer2D._get_container_recognition(pose_estimation_face_roi, face_recognition_response.recognitions)
            for pose_estimation_face_roi in pose_estimation_face_rois
        ]

        face_labels = [PeopleRecognizer2D._get_best_label(r) for r in face_recognitions]

        # Face properties service call
        if self._enable_age_gender_detection:
            self._logger.info("_get_face_properties...")
            face_image_msg_array = [self._bridge.cv2_to_imgmsg(PeopleRecognizer2D._image_from_roi(image, r.roi), "bgr8") for
                                    r in face_recognitions]
            face_properties_response = self._call(
                self._face_properties_srv, GetFaceProperties.Request(face_image_array=face_image_msg_array))
            face_properties_array = face_properties_response.properties_array
            # Fewer properties than faces would silently drop people, which looks like nobody is there
            if len(face_properties_array) != len(face_recognitions):
                raise RuntimeError("{} gave properties of {} faces, asked for {}".format(
                    self._face_properties_srv.srv_name, len(face_properties_array), len(face_recognitions)))
        else:
            face_properties_array = [FaceProperties()] * len(face_recognitions)

        # Color Extractor service call
        if self._enable_shirt_color_extraction:
            self._logger.info("_get_color_extractor...")
            shirt_colors_array = []
            for r in face_recognitions:
                shirt_roi = PeopleRecognizer2D._shirt_roi_from_face_roi(r.roi, image.shape)
                shirt_image_msg = self._bridge.cv2_to_imgmsg(PeopleRecognizer2D._image_from_roi(image, shirt_roi))
                try:
                    color_extractor_response = self._call(self._color_extractor_srv,
                                                          Recognize.Request(image=shirt_image_msg))
                except RuntimeError as e:
                    self._logger.error("Color extractor service request failed: {}".format(e))
                    warnings.append("shirt colors unavailable: {}".format(e))
                    shirt_colors = []
                else:
                    if color_extractor_response.recognitions:
                        shirt_colors = [p.label for p in
                                        color_extractor_response.recognitions[0].categorical_distribution.probabilities]
                    else:
                        warnings.append("shirt colors unavailable: {} found no colors".format(
                            self._color_extractor_srv.srv_name))
                        shirt_colors = []
                shirt_colors_array.append(shirt_colors)
        else:
            shirt_colors_array = [[]] * len(face_recognitions)

        # Prepare image annotation labels and People message
        for face_label, face_properties, shirt_colors, body_parts, face_recognition in zip(face_labels,
                                                                                           face_properties_array,
                                                                                           shirt_colors_array,
                                                                                           body_parts_array,
                                                                                           face_recognitions):

            temp_label = PeopleRecognizer2D._face_properties_to_label(face_properties) + \
                         PeopleRecognizer2D._shirt_colors_to_label(shirt_colors)

            if face_label:
                image_annotations.append(face_label + " " + temp_label)
            else:
                image_annotations.append(temp_label)

            people.append(Person2D(name=face_label or "",
                                   age=face_properties.age,
                                   gender=face_properties.gender,
                                   gender_confidence=face_properties.gender_confidence,
                                   shirt_colors=shirt_colors,
                                   body_parts=body_parts,
                                   face=face_recognition))

        cv_image = image_writer.get_annotated_cv_image(image,
                                                       recognitions=face_recognitions,
                                                       labels=image_annotations)

        # One warning per kind of failure, not one per person
        return people, cv_image, list(dict.fromkeys(warnings))
