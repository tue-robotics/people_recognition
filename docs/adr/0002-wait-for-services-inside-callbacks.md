# Wait for dependent services inside the service callback

`people_recognition_2d_node` and `people_recognition_3d_node` call their dependent services (pose estimation, face recognition, the 2D recognition, ...) from inside their own service callback and wait for each answer with `Client.call`, like the ROS 1 code did. In rclpy that only works when the answers can be handled while the callback waits, so each recognizer puts its clients in their own callback group and the nodes spin a `MultiThreadedExecutor`; with the default single-threaded executor the node deadlocks on its first request. We kept this over an asynchronous rewrite because it keeps the recognition logic as readable, and as close to the ROS 1 code, as it was.

## Considered Options

- **Asynchronous chain of callbacks (`call_async` with done callbacks, no waiting)**: also correct, but splits one readable recognition into many callbacks.

## Consequences

- Do not replace the `MultiThreadedExecutor` with `rclpy.spin(node)`, and do not move the clients into the node's default callback group: either brings the deadlock back. The tests call the node from a client and fail when it deadlocks.
- A node handles one recognition request at a time; a second request waits until the first is answered.
