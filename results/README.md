# Results files

All trial files share the same columns and the same 20 start positions
([protocol](../docs/protocol.md)). `success` is scored by hand.

**[trials_pick_red.csv](trials_pick_red.csv)**: the three complete 20-trial sessions.

| Label | Policy | Session |
|---|---|---|
| `100000_camera_shifted` | original | 2026-11-12, front camera about 13-25 px off its recording position |
| `100000_2026-12-26` | original, same checkpoint | 2026-12-26, base aligned to a November picture |
| `aug_100000_2026-12-26_base_rotated` | with image augmentation | 2026-12-26, base found turned by about 5 degrees afterwards |

**Incomplete runs**, not used for any success rate:

- [trials_aug_before_realign.csv](trials_aug_before_realign.csv): the first 3 trials of the
  augmentation policy on 2026-12-26, stopped to check the arm base.
- [trials_camera_aligned_unfinished.csv](trials_camera_aligned_unfinished.csv): the original policy
  with the camera back at its recording position. Trials 4-20 are blank because they were never run.

**Offline comparison** of predicted and recorded actions, on 5 training episodes (not held out):

- [offline_eval_original.txt](offline_eval_original.txt)
- [offline_eval_augmentation.txt](offline_eval_augmentation.txt)

```
so101-offline-eval --policy tronghle/act_so101_pick_red --repo-id tronghle/so101_pick_red_trimmed \
    --episodes 2 17 20 39 58 --perturb front_shift
```

The second file uses the same command with `tronghle/act_so101_pick_red_aug`. The policies and
the dataset are public on Hugging Face, so anyone can repeat it.
