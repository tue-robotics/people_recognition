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
