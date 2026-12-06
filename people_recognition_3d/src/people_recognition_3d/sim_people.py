"""
People at fixed places in the simulated world, and which of them the camera sees.

In simulation there is no people detector: the dummy people recognition reports the people of a list instead. A list
in the world frame ("a person standing near the kitchen, waving") is only reported while the person is in front of the
camera, so HERO has to look at the right place to find them, as on the real robot.

A person of the list is a dict with the position in the world frame and what perception would tell about them:

    {'x': 12.25, 'y': 2.2, 'posture': 'standing', 'tags': ['LWaving'], 'shirt_colors': ['red']}

'height' is the height of the person's centre above the floor; by default 1.0 m standing, 0.7 m sitting, 0.3 m lying.
Walls and furniture do not hide anyone: a person within range and inside the horizontal field of view is seen.
"""
import math

import numpy as np

#: Height of the centre of a person above the floor, per posture
CENTRE_HEIGHT = {'standing': 1.0, 'sitting': 0.7, 'lying': 0.3}
#: How tall a person is above the floor, per posture, and how wide (m): the box around them in the image
PERSON_HEIGHT = {'standing': 1.8, 'sitting': 1.3, 'lying': 0.5}
PERSON_WIDTH = {'standing': 0.6, 'sitting': 0.7, 'lying': 1.8}
#: The world's east, north and up as seen by a level camera (optical frame: x right, y down, z ahead), for people
#: given in the camera frame
LEVEL_CAMERA_AXES = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
#: Points nearer than this in front of the camera (m) are not projected
MIN_PROJECTED_DEPTH = 0.1
#: Half the horizontal field of view of HERO's head camera (Xtion: 58 degrees), when the camera info has none
DEFAULT_TAN_HALF_FOV = math.tan(math.radians(29.0))


def tan_half_fov(width, fx):
    """tan of half the horizontal field of view, from the camera info (image width and focal length in pixels)"""
    if not width or not fx:
        return DEFAULT_TAN_HALF_FOV
    return width / (2.0 * fx)


def people_in_view(world_people, rotation, translation, tan_half_horizontal_fov, max_range=6.0, min_range=0.3):
    """
    The people of the list the camera sees, with their position in the camera frame.

    The camera frame is the optical frame: x to the right in the image, y down, z away from the camera.

    Example: a camera at (0, 0, 1) in the world looking along the world x axis sees a person at (3, 0), 3 m ahead,
    but not one at (-3, 0) behind it, nor one at (3, 4), outside the field of view.

    :param world_people: list of dicts with 'x' and 'y' in the world frame (see the module docstring)
    :param rotation: 3x3 rotation of the transform from the world frame to the camera frame
    :param translation: translation (3) of that transform
    :param tan_half_horizontal_fov: tan of half the horizontal field of view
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
        if z < min_range or math.hypot(x, z) > max_range or abs(x) > z * tan_half_horizontal_fov:
            continue
        seen.append((person, (float(x), float(y), float(z))))
    return seen


def world_axes_in_camera(rotation):
    """The world's east, north and up (unit vectors) in the camera frame, from the world -> camera rotation"""
    rotation = np.asarray(rotation, dtype=float)
    return tuple(tuple(rotation[:, i]) for i in range(3))


def person_image_points(person, centre, axes, fx, fy, cx, cy):
    """
    The corners of an upright box around a person, from the floor to the top of their head, projected into the camera
    image: what the real people detector's keypoints span, so that the world model can keep the person's picture
    (ed_people_recognition keeps the box of the keypoints).

    Example: a person standing 3 m ahead of a level camera 1 m above the floor (centre at the camera's height), with
    focal length 500 and the image centre at (320, 240) -> points from u 264.4 to 375.6 and v 91.9 to 425.2 (the
    nearest corners, 2.7 m away, are the outermost)

    :param person: dict of the list (posture; 'height' of the centre, optional)
    :param centre: the person's centre in the camera frame (x, y, z), as people_in_view gives it
    :param axes: the world's east, north and up in the camera frame (world_axes_in_camera, or LEVEL_CAMERA_AXES)
    :param fx, fy, cx, cy: the camera's focal lengths and principal point, in pixels (K of the camera info)
    :return: list of (u, v) in pixels, for the corners in front of the camera
    """
    posture = person.get('posture', 'standing')
    centre_height = person.get('height', CENTRE_HEIGHT.get(posture, 1.0))
    height, half_width = PERSON_HEIGHT.get(posture, 1.8), PERSON_WIDTH.get(posture, 0.6) / 2.0
    east, north, up = (np.asarray(a, dtype=float) for a in axes)
    points = []
    for de in (-half_width, half_width):
        for dn in (-half_width, half_width):
            for dz in (-centre_height, height - centre_height):
                x, y, z = np.asarray(centre, dtype=float) + de * east + dn * north + dz * up
                if z >= MIN_PROJECTED_DEPTH:
                    points.append((fx * x / z + cx, fy * y / z + cy))
    return points

