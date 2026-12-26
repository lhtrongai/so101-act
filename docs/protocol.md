# Evaluation protocol

- Cells are numbered as seen from the robot base, with the front camera on the left:
  ```
  1 2 3   <- far from the robot
  4 5 6
  7 8 9   <- close to the robot
  ```
- 20 trials per condition, fixed in advance: red cell cycles 1-9, black cell from a fixed table,
  red pose split evenly over standing, lying and tilted (as in the demonstrations).
- Each trial starts from the rest pose with a fresh `lerobot-rollout` run.
- Success within the first 30 s: red object fully inside the box, gripper released, arm back at
  rest, black object not pushed in. Moving again after that is noted but not a failure.
- Trials outside the training region (red object outside the square, stacked on the black one)
  are kept out of the success rate; the policy does not grasp in either case.
