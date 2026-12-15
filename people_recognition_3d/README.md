# people_recognition_3d

Uses the image_recognition package to annotate 2D RGB images with people.
This package then does the extention to 3D and adds more annotations on the added information.

## Usage:
The test data in `test/assets` are ROS 1 bags. Convert them once with the
[rosbags](https://pypi.org/project/rosbags/) tool (`rosbags-convert --src <bag> --dst <folder>`), then play them with
`ros2 bag play <folder> --loop`.

```bash
ros2 run people_recognition_3d people_recognition_3d_node --ros-args \
  --params-file $(ros2 pkg prefix people_recognition_3d)/share/people_recognition_3d/config/config.yaml \
  -p enable_topic_mode:=true \
  -r rgb:=/hero/head_rgbd_sensor/rgb/image_raw \
  -r depth:=/hero/head_rgbd_sensor/depth_registered/image \
  -r camera_info_depth:=/hero/head_rgbd_sensor/rgb/camera_info
```

The node needs `people_recognition_2d_node` to be running, it calls its `detect_people` service.
