# ACT on a real SO-101 arm: the results and the evidence behind them

I assembled an SO-101 arm, recorded 72 demonstrations and trained an ACT policy that picks up a red
hexagon and drops it into a box, with a black hexagon of the same shape next to it as a
distractor. This repo tells what happened on the real arm, including what went wrong, and links
every step to the data, picture or script behind it. Training and control use
[LeRobot](https://github.com/huggingface/lerobot).

[![SO-101 arm picking the red hexagon and dropping it into the box, 4x speed](docs/demo_4x.webp)](docs/demo_4x.mp4?raw=true)

*ACT policy on a real SO-101 arm: 20/20 successes on a fixed 20-trial test. Video: example runs
from the test positions, at 4x speed ([sharper copy](docs/demo_4x.mp4?raw=true), [real-time version](docs/demo_realtime.mp4?raw=true)).*

**What I learned**

1. **The setup is part of the experiment, so measure and log it, from the first demonstration on.** It
   changed twice without my noticing: a little between the two recording sessions, and more before the
   November test. That test has no picture of the arm base and no exact time, so its 3 failures can no
   longer be explained. In December, pictures before and after the sessions showed that the arm base
   had turned.
2. **20 trials are few.** 17/20 and 20/20 look different, but chance alone could explain the gap
   (Fisher's exact test, p = 0.23).
3. **Find the cause before retraining.** I trained a second policy to fix a camera shift. The original
   policy later scored 20/20 with nearly the same shift still there.

## Results

| Session | Policy | Successes | Wilson 95% CI |
|---|---|---|---|
| 2026-11-12 | Original | 17/20 (85%) | 64-95% |
| 2026-12-26 | Original, same checkpoint | **20/20 (100%)** | 84-100% |
| 2026-12-26 | With image augmentation, arm base found turned afterwards | 15/20 (75%) | 53-89% |

All three sessions use the same 20 start positions, fixed in advance ([protocol](docs/protocol.md)).
Every scored trial is in [trials_pick_red.csv](results/trials_pick_red.csv). The sessions are not pooled,
because the arm was mounted again between them or its base had moved. The CSV labels are explained in
[results/README.md](results/README.md).

## The story

### 1. First test: 17/20

The policy was trained for 100k steps on the 72 demonstrations. In November it failed trials 1, 15
and 19. Several grasps in that session, failed or not, landed slightly to the right of the object.

*Evidence: the `100000_camera_shifted` rows and their notes in
[trials_pick_red.csv](results/trials_pick_red.csv).*

### 2. First suspect: the table had moved

The demonstrations were recorded in two sessions, and the front view already differed by about 5 px
between them (episodes 0-44 and 45-71). Before the test the table had shifted further, and I had not
recorded its position. In the front camera the whole scene now appeared about 13-25 px away from where the policy had learned to see it.

![The white square and the box appear twice in the overlay](docs/evidence/camera_shift_2026-11-13.jpg)

Shifting the recorded front images by 20 px in software raised the base-joint error from 1.20 to
2.25 degrees, so the policy does depend on where the scene sits in the image. That made the shift
the first suspect. The real arm did not confirm it: with the camera view lined up with the
recordings again, the policy passed the 3 trials that were scored, but looked worse in repeated informal
tries, so that run was never finished.

*Evidence: the picture above (saved in the night of 12 to 13 November; the exact hour of the test
was not noted) and [offline_eval_original.txt](results/offline_eval_original.txt), produced by
[offline_eval.py](src/so101_act/offline_eval.py) on 5 recorded training episodes, and the 3 scored
trials in [trials_camera_aligned_unfinished.csv](results/trials_camera_aligned_unfinished.csv). The
informal tries were not logged. The 5 px step between the recording sessions can be measured on the
[dataset](https://huggingface.co/datasets/tronghle/so101_pick_red_trimmed) with
`so101-camera sessions --repo-id tronghle/so101_pick_red_trimmed`; its output was not saved here.*

### 3. An attempt to fix it: image augmentation

I trained a second policy on the same data with random shifts, rotations and colour changes.
Offline it did what it was meant to do, at a price:

| Mean joint error (degrees) | Original | With augmentation |
|---|---|---|
| Base joint, images as recorded | **1.20** | 1.45 |
| Base joint, front image shifted 20 px | 2.25 | **1.44** |
| Shoulder lift, images as recorded | **2.37** | 4.90 |

*Evidence: [offline_eval_original.txt](results/offline_eval_original.txt) and
[offline_eval_augmentation.txt](results/offline_eval_augmentation.txt).*

### 4. Back on the arm: two misses in three trials

In December the arm was mounted again. The augmentation policy missed two of its first three
trials, this time to the left. That could be the policy or the new mounting, so I stopped and
checked the mounting first.

*Evidence: [trials_aug_before_realign.csv](results/trials_aug_before_realign.csv), kept apart from
the scored sessions.*

### 5. Base realigned, original policy as the control: 20/20

I moved the arm base until it matched a picture from November to within about 1 px, then ran the original policy, whose
behaviour I already knew. It passed all 20 trials.

![Arm base in November, in December before the run, and both overlaid](docs/evidence/base_alignment_before_20of20.jpg)

The camera view was still about 19 px off the recordings during this session. So the shift alone does
not explain the failures in November.

![The scene during data collection, before the 20/20 run, and both overlaid](docs/evidence/view_shift_before_20of20.jpg)

*Evidence: the two pictures above (the shift is measured by matching the wood grain of the table) and
the `100000_2026-12-26` rows in [trials_pick_red.csv](results/trials_pick_red.csv).*

### 6. Augmentation policy, full test: 15/20, but the base had turned

The augmentation policy then failed trials 4, 7, 9, 18 and 20. It often missed and grasped again,
and in the failures this pushed the red object out of the area it can grasp from. A picture taken
after the session showed that the arm base had turned by about 5 degrees, while the table and the
square had not moved. The clamp was loose.

![Arm base after the 20/20 run, after the augmentation run, and both overlaid](docs/evidence/base_rotation_2026-12-26.jpg)

I can't tell when the base turned, so this result does **not** show that augmentation is worse. The
original policy already does the task, so I kept it.

*Evidence: the `aug_100000_2026-12-26_base_rotated` rows in
[trials_pick_red.csv](results/trials_pick_red.csv) and the picture above.*

### 7. The fix that stays: check the base, not only the camera

[base_check.py](src/so101_act/base_check.py) compares two points of the base plate with a reference
picture, after lining up the wood grain of the table. I wrote it after both runs, so it did not guard them;
this is what it says about the pictures saved that evening, compared with one taken before the
20/20 run:

| Picture | Tip moved | Corner moved | Verdict |
|---|---|---|---|
| [19:33, after the 20/20 run](docs/evidence/front_1933_after_20of20.png) | 0.3 px | 0.1 px | MATCH |
| [20:27, after the augmentation run](docs/evidence/front_2027_after_augmentation.png) | 3.7 px | 2.8 px | NO MATCH |
| [20:31, base turned back](docs/evidence/front_2031_base_turned_back.png) | 0.7 px | 0.9 px | MATCH |

Reproduce it without a robot (parts of the pictures outside the table are blacked out):

```
pip install opencv-python numpy
PYTHONPATH=src python -m so101_act.base_check --ref docs/evidence/front_1849_before_20of20.png \
    --image docs/evidence/front_2027_after_augmentation.png
```

## What is still not known

- **Why November gave 17/20 and December 20/20.** The view shift alone does not explain it, since it
  was there in both. A loose clamp is possible, but no picture shows the base during the November
  test. Chance is possible too.
- **Whether augmentation helps or hurts on the real arm.** That needs both policies tested with the
  base fixed.

## Lessons for the next task

- Long idle segments at the start of demos (here about 7 s, waiting for a spoken cue) teach the
  policy to stay still from the start pose; trim them, but keep about 1 s of rest at the end so
  it learns to stop.
- Low training loss is not success on the arm: keep several checkpoints and pick by real trials.
- Measure the training bottleneck before choosing a GPU (`data_s` against `updt_s` in the log).
- Look at every camera image before a session; indices change when cables are replugged.
- Before every session, recording sessions included, compare the scene with a reference picture:
  table, tripod, arm base, clamp, box and start square. Mark their positions on the table and floor.
- Do not move the table or the tripod between recording and evaluation.
- Clamp the arm base at two points so it cannot turn, and compare a picture of the base with a
  reference before and after every block of trials.

## Setup

| Item | Value |
|---|---|
| Robot | SO-101 follower (12 V servos) + leader arm |
| Cameras | front: Logitech C270 on a tripod; wrist: UVC module on the gripper; both 640x480 at 30 fps |
| Dataset | 72 episodes, every ordered (red cell, black cell) pair once, 23,783 frames after trimming |
| Policy | ACT, LeRobot defaults (chunk 100, ResNet18, both cameras, batch 8), 100k steps |
| Downloads | [dataset](https://huggingface.co/datasets/tronghle/so101_pick_red_trimmed), [original policy](https://huggingface.co/tronghle/act_so101_pick_red), [policy with augmentation](https://huggingface.co/tronghle/act_so101_pick_red_aug) |
| Training | one rented RTX 3090: 0.124 s/step, 3.5 h, about 2 USD |
| LeRobot | commit `38b975c` (pinned for every machine) |

## More

- [How to install, train and evaluate](docs/usage.md)
- [Evaluation protocol and start positions](docs/protocol.md)

## License

Apache-2.0, the same license as LeRobot. See `LICENSE`.
