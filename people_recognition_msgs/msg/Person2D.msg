string name
uint8 age
uint8 gender
float64 gender_confidence
string posture
string emotion
string[] shirt_colors
# The properties of this person that a module of the pipeline failed to measure, e.g. ["shirt_colors"] when the colour
# extractor's request failed. Their fields are then empty, which does not mean that nothing was seen. Empty when every
# module ran.
string[] failed_properties
image_recognition_msgs/Recognition[] body_parts
image_recognition_msgs/Recognition face
