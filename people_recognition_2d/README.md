# People Recognition 2D
Node for people recognition in 2D. Defined as a service and not a publisher/subscriber.

## Custom dependencies
- [image_recognition_pose_estimation](https://github.com/tue-robotics/image_recognition/tree/ros2/image_recognition_pose_estimation)
- [image_recognition_face_recognition](https://github.com/tue-robotics/image_recognition/tree/ros2/image_recognition_face_recognition)
- [image_recognition_age_gender](https://github.com/tue-robotics/image_recognition/tree/ros2/image_recognition_age_gender)
- [image_recognition_color_extractor](https://github.com/tue-robotics/image_recognition/tree/ros2/image_recognition_color_extractor)
- [image_recognition_interfaces](https://github.com/tue-robotics/image_recognition/tree/ros2/image_recognition_interfaces)

# How To
### Start the dependent nodes
The relative namespaces of the dependent nodes must be as follows so that their advertised services are the same as the values of the [parameters](#parameters) of people recognition node:
```
ros2 run image_recognition_pose_estimation pose_estimation_node --ros-args -r __ns:=/pose_estimation

ros2 run image_recognition_face_recognition face_recognition_node --ros-args -r __ns:=/face_recognition

ros2 run image_recognition_age_gender face_properties_node --ros-args -r __ns:=/face_recognition

ros2 run image_recognition_color_extractor color_extractor_node
```

### Run the people recognition node and service
```
ros2 run people_recognition_2d people_recognition_2d_node
```
This will create a service `detect_people` of type `RecognizePeople2D` and which requires a color image
(`sensor_msgs/Image`) as input in the service request and returns `people` in the response which is an array of
custom message type `people_recognition_interfaces/msg/Person2D`.

Always check `success` in the response first. `success: false` means the recognition failed (for example a service
above did not answer within `service_timeout`); `people` is then empty and says nothing about who is in the image,
and `message` says why. With `success: true`, an empty `people` really means nobody was seen, and `message` lists
what was left out, such as shirt colors when the color extractor failed. See
[docs/adr/0001-report-recognition-failure-in-the-response.md](../docs/adr/0001-report-recognition-failure-in-the-response.md).

### Parameters
| Name                            | Default Value                          |
|---------------------------------|----------------------------------------|
| `pose_estimation_srv_name`      | `pose_estimation/recognize`            |
| `face_recognition_srv_name`     | `face_recognition/recognize`           |
| `face_properties_srv_name`      | `face_recognition/get_face_properties` |
| `color_extractor_srv_name`      | `extract_color`                        |
| `enable_age_gender_detection`   | `true`                                 |
| `enable_shirt_color_extraction` | `true`                                 |
| `service_timeout`               | `30.0` (seconds to wait for each service above) |

### Message definition of Person2D
```
string name
uint8 age
uint8 gender
float64 gender_confidence
string posture
string emotion
string[] shirt_colors
image_recognition_interfaces/Recognition[] body_parts
  image_recognition_interfaces/CategoricalDistribution categorical_distribution
    image_recognition_interfaces/CategoryProbability[] probabilities
      string label
      float32 probability
    float32 unknown_probability
  sensor_msgs/RegionOfInterest roi
    uint32 x_offset
    uint32 y_offset
    uint32 height
    uint32 width
    bool do_rectify
  uint32 group_id
```
### Test service
```
ros2 run people_recognition_2d people_recognition_2d_srv_test -s detect_people image test/assets/example.jpg
```
(run it from the `people_recognition_2d` source folder, so the image path is found)
```
```

# Work Flow
The node first calls the recognize services of the pose_estimation and face_recognition nodes. ROIs of faces are extracted from
the recognitions returned by pose_estimation and are associated with the recognitions returned by face_recognition through the
face ROIs to create a `Person2D` object. The ROIs of body parts returned by pose_estimation are associated with each
`Person2D` object. Face images are sent to the face properties node and properties (age and gender) are extracted and
assoicated with each 'Person2D' object. The ROIs of the faces are shifted vertically to approximate the ROIs of
the shirts. These are sent to the color extractor to get the dominant colors.
