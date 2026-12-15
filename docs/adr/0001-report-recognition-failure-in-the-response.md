# Report a recognition failure in the response

The responses of `RecognizePeople2D` and `RecognizePeople3D` carry `bool success` and `string message`, and a failed recognition answers `success: false` with an empty `people`. In ROS 1 a failure raised in the service callback made the caller's call fail, and `ed_people_recognition` relied on that; in ROS 2 a Python exception in a callback stops the whole node, and answering an empty `people` would make a broken recognition look exactly like an image with nobody in it. Callers must check `success` before they use `people`.

## Considered Options

- **Answer an empty `people` on failure**: dropped, because a caller then concludes that nobody is there when the recognition broke.
- **Let the exception escape the callback**: dropped, because it stops the node for every later request.

## Consequences

- Only a failure of the shirt color extractor is partial: the people come back without shirt colors, `success` stays true and `message` says what is missing. A failure of pose estimation, face recognition or age and gender is a failure of the whole recognition, because without them people would come back missing or as unknown persons.
- `people_recognition_3d` waits longer for the 2D recognition (`service_timeout` 60 s) than the 2D recognition waits for its own services (30 s), so that a 2D failure reaches it as `success: false` instead of as its own timeout.
- `ed_people_recognition` must check `success` when it is ported to ROS 2.
