# ACT on a real SO-101 arm: data checks, training and evaluation

Imitation learning on a self-assembled SO-101 arm (Feetech STS3215 servos, leader-follower
teleoperation) with [LeRobot](https://github.com/huggingface/lerobot). This repo holds the
tools around LeRobot that turned 72 teleoperated demonstrations into a policy measured on the
real arm, plus the diagnosis of what made it fail.

[![SO-101 arm picking the red hexagon and dropping it into the box, 4x speed](docs/demo_4x.webp)](docs/demo_realtime.mp4)

*ACT policy on a real SO-101 arm: 20/20 successes on a fixed 20-trial test. Video: example runs
from the test positions, at 4x speed ([real-time version](docs/demo_realtime.mp4)).*

**Task.** Pick a red silicone hexagon and drop it into a box, with a black hexagon of the same
shape always present as a distractor. Both objects are shuffled across a 3x3 grid of start
cells inside a taped square; the red one stands, lies or leans.

**Results on the real arm.** Every session used the same fixed 20 trials:

| Session | Policy | Successes | Rate | Wilson 95% CI |
|---|---|---|---|---|
| 2026-12-26 | ACT, 100k steps | 20/20 | 100% | 84-100% |
| 2026-11-12 | ACT, 100k steps (same checkpoint) | 17/20 | 85% | 64-95% |
| 2026-12-26 | ACT with image augmentation, arm base found rotated afterwards | 15/20 | 75% | 53-89% |

The sessions are reported separately and not pooled, because the setup was not identical: the arm
was taken off the table and mounted again between November and December, and its base turned by
about 5 degrees around the time of the 15/20 session.

## Setup

| Item | Value |
|---|---|
| Robot | SO-101 follower (12 V servos) + leader arm |
| Cameras | front: Logitech C270 on a tripod; wrist: UVC module on the gripper; both 640x480 at 30 fps |
| Dataset | 72 episodes, every ordered (red cell, black cell) pair once, 23,783 frames after trimming |
| Policy | ACT, LeRobot defaults (chunk 100, ResNet18, both cameras, batch 8), 100k steps |
| Training | one rented RTX 3090: 0.124 s/step, 3.5 h, about 2 USD |
| LeRobot | commit `38b975c` (pinned for every machine) |

## Install

On a machine that already has LeRobot (editable install) in its environment:

```
git clone https://github.com/lhtrongai/so101-act.git
cd so101-act
uv pip install -e .
```

On a fresh GPU pod: `bash scripts/setup_pod.sh` (installs LeRobot at the pinned commit too).

## Pipeline

1. **Check the recorded data** (seconds, no video decoding):
   `so101-check-dataset --repo-id <user>/<dataset>`
   Prints per-episode idle time at start and end, joint jumps, leader-follower lag, gripper
   range, end offset and mid-task pauses, compared with the dataset median.

2. **Trim idle segments** into a new dataset (the source is never modified):
   `so101-trim --src-repo-id <user>/<dataset> --dst-repo-id <user>/<dataset>_trimmed`
   Keeps 0.5 s of rest before motion and 1 s after it.

3. **Train** on a GPU pod: benchmark 200 steps, then the full run, then upload all checkpoints
   before stopping the pod:
   ```
   bash scripts/train_act.sh <user>/<dataset>_trimmed <user>/act_<name> 200
   bash scripts/train_act.sh <user>/<dataset>_trimmed <user>/act_<name>
   bash scripts/upload_checkpoints.sh <user>/act_<name>
   ```

4. **Evaluate on the real arm** with a fixed list of 20 start configurations, one fresh run
   per trial, scored by hand in a CSV (`results/trials_pick_red.csv`):
   ```
   so101-eval-session results/trials_pick_red.csv --label <label> --policy <user>/act_<name> --front 0 --wrist 2
   so101-success-rate results/trials_pick_red.csv --by red_pose
   ```
   The session tool shows each start configuration, runs the rollout, asks for the score and
   saves after every trial. `scripts/rollout.ps1` runs a single rollout by hand.

5. **Diagnose** without the robot:
   - `so101-offline-eval`: run the policy on recorded frames and compare with the demonstrations,
     optionally with lighting or camera-shift perturbations.
   - `so101-camera sessions|compare|align`: find where the camera moved between recording
     sessions, compare live views with recorded ones, and realign a camera live in Rerun.

## Evaluation protocol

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

## Diagnosing the three failures of 2026-11-12

In all three failures (trials 1, 15 and 19) the policy missed the first grasp; the misses in the
session tended to land slightly to the right of the object. The front camera was about 13-25 px
off its recording position.

| Check | Result |
|---|---|
| Arm hardware | Replaying a recorded episode still grasps correctly |
| Policy on recorded frames | Base-joint error about 1.2 degrees, no side bias; failing cells no worse than good ones |
| Wrist camera mount | Gripper fingers at the same pixels as during recording |
| Lighting | Front 7% brighter or wrist 10% darker (simulated on recorded frames): no change |
| Camera between recording sessions | Moved once by about 5 px (episodes 45-71); robot, square and box moved together, so only the camera moved |
| Front camera position | A 20 px shift (simulated) doubles the base-joint error, 1.17 to 2.53 degrees |

Offline, the policy is sensitive to where the front camera sits, so the camera is one suspect.
Another is the base clamp: on 2026-12-26 it was found to be loose enough for the base to turn by
itself. A base turned the same way in November would push grasps to the right, as seen then, but
no picture from that session can confirm it. The cause stays unproven.

## Trained but not adopted: image augmentation

A second policy was trained on the same data with LeRobot image augmentation (random shifts up to
5%, rotation up to 5 degrees, colour jitter). Mean joint error on 5 recorded training episodes:

| Joint error (degrees) | Without augmentation | With augmentation |
|---|---|---|
| Base joint, original images | 1.20 | 1.45 |
| Base joint, front image shifted 20 px | 2.25 | 1.44 |
| Shoulder lift, original images | 2.37 | 4.90 |

Augmentation removed the sensitivity to a camera shift but was less accurate on unshifted images.

On the real arm it scored 15/20 (failed trials 4, 7, 9, 18 and 20). It often missed and grasped
again, in successful trials too; in the failures this pushed the red object out of the area the
policy can reach. This does not show that augmentation is worse: pictures before and after the
session show the base about 5 degrees apart, and it is not known when it turned. The first policy
already does the task, so this one was not pursued further. Three earlier trials (1 success) were
run before the base was realigned and are not counted.

## Lessons kept for the next task

- Long idle segments at the start of demos (here about 7 s, waiting for a spoken cue) teach the
  policy to stay still from the start pose; trim them, but keep about 1 s of rest at the end so
  it learns to stop.
- Low training loss is not success on the arm: keep several checkpoints and pick by real trials.
- Measure the training bottleneck before choosing a GPU (`data_s` against `updt_s` in the log).
- Look at every camera image before a session; indices change when cables are replugged.
- Tape the tripod position and do not move the table between recording and evaluation.
- Clamp the arm base at two points so it cannot turn, and compare a picture of the base with a
  reference before and after every block of trials.

## License

Apache-2.0, the same license as LeRobot. See `LICENSE`.
