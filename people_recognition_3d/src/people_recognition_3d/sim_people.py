"""
People at fixed places in the simulated world, and which of them the camera sees.

In simulation there is no people detector: the dummy people recognition reports the people of the world instead, only
while they are in front of the camera, so HERO has to look at the right place to find them, as on the real robot.

The people of a world are the Gazebo models that the world's objects file (e.g. hero_bringup
parameters/simulator/worlds/impuls/objects_sdf.yaml) marks with how the people pipeline would see them
(people_of_world):

    - {id: person-kitchen, type: person_standing, x: 12.25, y: 2.2, z: 0.0, yaw: -2.38,
       person: {posture: standing, tags: [LNotHolding, RNotHolding], shirt_colors: [white]}}

so that what is reported and what the camera shows (the model) are written in one place. A person is a dict: x, y and
yaw in the world frame, posture, tags, shirt_colors, name (empty for someone HERO does not know), and optionally the
height of their centre above the floor and failed_properties (what a failing module of the pipeline did not measure,
e.g. [shirt_colors], to test that failure). Walls and furniture do not hide anyone.
"""
import math

import numpy as np
from image_geometry import PinholeCameraModel

#: Height of the centre of a person above the floor, per posture
CENTRE_HEIGHT = {'standing': 1.0, 'sitting': 0.7, 'lying': 0.3}
#: How tall a person is above the floor, per posture (m): the box around them in the image
PERSON_HEIGHT = {'standing': 1.8, 'sitting': 1.3, 'lying': 0.5}
#: A person's footprint per posture (m): along their body (their yaw) and across it
PERSON_FOOTPRINT = {'standing': (0.6, 0.6), 'sitting': (0.7, 0.7), 'lying': (1.8, 0.6)}
#: The world's east, north and up as seen by a level camera (optical frame: x right, y down, z ahead)
LEVEL_CAMERA_AXES = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
#: Points nearer than this in front of the camera (m) are not projected
MIN_PROJECTED_DEPTH = 0.1
#: Half the field of view of HERO's head camera (Xtion: 58 by 45 degrees), when the camera info has none
DEFAULT_TAN_HALF_FOV = math.tan(math.radians(29.0))
DEFAULT_TAN_HALF_VERTICAL_FOV = math.tan(math.radians(22.5))


def people_of_world(objects):
    """
    The people among a world's objects: the entries of its objects file that have `person`, with their place.

    >>> people_of_world([{"id": "person-kitchen", "type": "person_standing", "x": 12.25, "y": 2.2, "yaw": -2.38,
    ...                   "person": {"posture": "standing"}}, {"id": "apple-1", "type": "apple", "x": 1, "y": 1}])
    [{'posture': 'standing', 'id': 'person-kitchen', 'x': 12.25, 'y': 2.2, 'yaw': -2.38}]
    """
    return [dict(entry['person'], id=entry['id'], x=float(entry['x']), y=float(entry['y']),
                 yaw=float(entry.get('yaw', 0.0)))
            for entry in objects or [] if entry.get('person')]


def tan_half_fov(size, focal_length, default=DEFAULT_TAN_HALF_FOV):
    """
    tan of half the field of view along one image axis, from the camera info (the image's width and fx, or its height
    and fy, in pixels)

    >>> tan_half_fov(640, 320)
    1.0
    """
    if not size or not focal_length:
        return default
    return size / (2.0 * focal_length)


def people_in_view(world_people, rotation, translation, tan_half_horizontal_fov,
                   tan_half_vertical_fov=DEFAULT_TAN_HALF_VERTICAL_FOV, max_range=6.0, min_range=0.3):
    """
    The people the camera sees (their centre inside the field of view, within range), with their position in the camera
    frame. The camera frame is the optical frame: x to the right in the image, y down, z away from the camera.

    Example: a camera at (0, 0, 1) in the world looking along the world x axis sees a person at (3, 0), 3 m ahead,
    but not one at (-3, 0) behind it, nor one at (3, 4), outside the field of view.

    :param world_people: list of person dicts with 'x' and 'y' in the world frame (see the module docstring)
    :param rotation: 3x3 rotation of the transform from the world frame to the camera frame
    :param translation: translation (3) of that transform
    :param tan_half_horizontal_fov: tan of half the horizontal field of view
    :param tan_half_vertical_fov: tan of half the vertical field of view (a person above or below the image is not seen)
    :param max_range: people further away than this (m) are not seen
    :param min_range: people closer than this (m, along the view direction) are not seen
    :return: list of (person dict, (x, y, z) in the camera frame)
    """
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    seen = []
    for person in world_people:
        height = person.get('height', CENTRE_HEIGHT.get(person.get('posture', 'standing'), 1.0))
        x, y, z = rotation.dot([float(person['x']), float(person['y']), float(height)]) + translation
        if (z < min_range or math.hypot(x, z) > max_range or abs(x) > z * tan_half_horizontal_fov
                or abs(y) > z * tan_half_vertical_fov):
            continue
        seen.append((person, (float(x), float(y), float(z))))
    return seen


def world_axes_in_camera(rotation):
    """The world's east, north and up (unit vectors) in the camera frame, from the world -> camera rotation"""
    rotation = np.asarray(rotation, dtype=float)
    return tuple(tuple(rotation[:, i]) for i in range(3))


def person_image_box(person, centre, axes, camera_info, width, height):
    """
    The box around a person in the camera image, from the floor to the top of their head and around their footprint
    (turned by their yaw), cut to the image: what the real people detector's keypoints span, so that the world model
    keeps the person's picture (ed_people_recognition keeps the box of the keypoints).

    Example: a person standing 3 m ahead of a level camera 1 m above the floor (focal length 500, image centre (320,
    240)) -> (264.4, 91.9, 375.6, 425.2): 0.6 m wide, 1.8 m tall, the nearest corners 2.7 m away

    :param person: person dict (posture, yaw; 'height' of the centre, optional)
    :param centre: the person's centre in the camera frame (x, y, z), as people_in_view gives it
    :param axes: the world's east, north and up in the camera frame (world_axes_in_camera)
    :param camera_info: sensor_msgs/CameraInfo with the colour camera's intrinsics (ROS's PinholeCameraModel projects)
    :param width: width of the colour image
    :param height: height of the colour image
    :return: (u_min, v_min, u_max, v_max) in pixels inside the image, or None when no part of the person is in it
    """
    camera = PinholeCameraModel()
    camera.fromCameraInfo(camera_info)
    posture = person.get('posture', 'standing')
    centre_height = person.get('height', CENTRE_HEIGHT.get(posture, 1.0))
    tall = PERSON_HEIGHT.get(posture, 1.8)
    along_size, across_size = PERSON_FOOTPRINT.get(posture, (0.6, 0.6))
    east, north, up = (np.asarray(a, dtype=float) for a in axes)
    yaw = float(person.get('yaw', 0.0))
    along = math.cos(yaw) * east + math.sin(yaw) * north
    across = -math.sin(yaw) * east + math.cos(yaw) * north
    centre = np.asarray(centre, dtype=float)
    corners = {(i, j, k): centre + da * along + dc * across + dz * up
               for i, da in enumerate((-along_size / 2.0, along_size / 2.0))
               for j, dc in enumerate((-across_size / 2.0, across_size / 2.0))
               for k, dz in enumerate((-centre_height, tall - centre_height))}
    pixels = [camera.project3dToPixel(point) for point in _in_front(corners)]
    if not pixels:
        return None
    us, vs = zip(*pixels)
    box = (max(0.0, min(us)), max(0.0, min(vs)), min(float(width), max(us)), min(float(height), max(vs)))
    return box if box[0] < box[2] and box[1] < box[3] else None


def _in_front(corners):
    """
    The points that bound the part of a box at least MIN_PROJECTED_DEPTH in front of the camera: its corners there, and
    every edge that crosses that depth cut at it. A box partly behind the camera then projects to the part in front of
    it, which near the camera fills more of the image than its far side alone; a point behind the camera would project
    mirrored.

    Example: an edge from 0.05 m to 0.65 m ahead gives its far end and its point at exactly 0.1 m

    :param corners: dict (i, j, k) -> corner in the camera frame, i, j, k in (0, 1): neighbours differ in one index
    :return: list of points, each at a depth of at least MIN_PROJECTED_DEPTH
    """
    points = [corner for corner in corners.values() if corner[2] >= MIN_PROJECTED_DEPTH]
    for key, a in corners.items():
        for axis in range(3):
            if key[axis] == 0:
                b = corners[tuple(1 if n == axis else v for n, v in enumerate(key))]
                if (a[2] - MIN_PROJECTED_DEPTH) * (b[2] - MIN_PROJECTED_DEPTH) < 0:
                    cut = a + (b - a) * (MIN_PROJECTED_DEPTH - a[2]) / (b[2] - a[2])
                    cut[2] = MIN_PROJECTED_DEPTH  # exactly: rounding puts it just in front or just behind
                    points.append(cut)
    return points
