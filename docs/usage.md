# How to run it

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
   - `so101-base-check`: check that the arm base has not moved or turned since a reference picture.
