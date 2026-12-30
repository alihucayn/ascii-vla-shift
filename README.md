# Sub-cell scene shifts in ASCII-VLA

Does an ASCII-observation policy react when the scene moves by part of a character cell?
This tests two released checkpoints from "ASCII Art Turns LLMs into VLA Controllers"
(Jiang, Xing, Zhao, Plancher, Chen, Balkcom, [arXiv:2606.21470](https://arxiv.org/abs/2606.21470)).
It is an independent check and is not affiliated with the authors.

## Result

**Shifting the scene by part of a character cell had no measurable effect on success for either model**, although it changes
17 to 37% of the non-blank characters the model reads.

![Success and text change against scene shift](figures/shift.png)

*Left: closed-loop success with 95% Wilson intervals; the axis starts at 70%. Right: share of non-blank characters in the
first frame that differ from the unshifted scene, after undoing any whole-cell move.*

| Shift | Text changed | 0.6B success | 0.6B minus no shift | 4B success | 4B minus no shift |
|---|---|---|---|---|---|
| none | 0% | 81.1% | – | 83.7% | – |
| 5 px | 17% | 80.2% | -0.9 [-3.2, +1.4] | 83.3% | -0.4 [-2.4, +1.6] |
| 10 px | 29% | 82.3% | +1.2 [-1.0, +3.4] | 82.0% | -1.7 [-3.9, +0.4] |
| 15 px | 17% | 80.8% | -0.3 [-2.6, +2.0] | 84.2% | +0.5 [-1.6, +2.6] |
| 20 px (control) | 0.05% | 80.5% | -0.6 [-2.7, +1.5] | 83.2% | -0.5 [-2.4, +1.4] |
| (5,5) px | 23% | 79.6% | -1.5 [-3.8, +0.8] | 84.2% | +0.5 [-1.7, +2.8] |
| (10,10) px | 37% | 80.8% | -0.3 [-2.7, +2.1] | 83.3% | -0.4 [-2.6, +1.8] |

998 scenes per cell. Differences are paired, in percentage points, with Newcombe 95% intervals.

- **How strong the null is:** the ten sub-cell comparisons with no shift have McNemar p of 0.14 or higher, without correction
  for multiple tests. The intervals reach down to -3.9 points, so a drop of up to about 4 points is not ruled out.
- **Sub-cell against whole-cell:** 5, 10 and 15 px do not differ measurably from the 20 px control either (`results/paired.csv`).
- **Single scenes do flip:** 10 to 15% of scenes change outcome under a sub-cell shift, but 9 to 11% also do under the
  whole-cell control. Much of this looks like sensitivity to moving the scene at all, not to its position within a cell.
- **First actions:** the action type matches the unshifted one in at least 99% of scenes. The MOVE target follows the scene in
  the median, to within the 10 px action grid, but 8 to 15% of targets land more than 60 px from where the shift would put them.
- **Failures:** collisions and wrong "unreachable" calls dominate in every condition; at most one episode per condition
  ended in an invalid action.

## Check against the released results

With no shift, on the same 1,000 held-out seeds:

| Model | This code | Authors' released result | Same outcome per scene |
|---|---|---|---|
| Qwen3-0.6B | 81.1% | 81.1% | 942 / 1,000 |
| Qwen3-4B | 83.6% | 83.1% | 967 / 1,000 |

## Limits

- One regime (Reachable-Simple), two model sizes, simulation only.
- Gripper, objects, goals and obstacles move together. Shifting only one of them was not tested.
- The gripper starts at the shifted position, but after its first MOVE it is back on the fixed 10 px action grid.
- Largest shift tested: 20 px in x, (10,10) px on the diagonal. No shifts in y alone.
- Redrawn frames are not always pixel-identical to the released ones: 5 of 8 checked were, and the rest differed in obstacle
  outlines, changing at most 3 of 5,184 characters.
- An A* teacher solves 946 of the 998 scenes under every shift. Restricting to those gives the same picture.

## Setup

- **Simulator, encoder, teacher:** the authors' own code, from `diagnostics.zip` in their
  [dataset repository](https://huggingface.co/datasets/cccat6/ASCII_Art_VLA). It is downloaded by `setup.sh`, imported
  unmodified, and not redistributed here.
- **Models:** Qwen3-0.6B and Qwen3-4B with the released stage-20 LoRA adapters, greedy decoding.
- **Scenes:** Reachable-Simple, held-out seeds 10000 to 10999. 998 of 1,000 keep every task entity in the gripper's
  range under all shifts; the other two are dropped.
- **Shift:** gripper, objects, goals and obstacles all move by the same whole number of pixels before the environment is
  built, so image, collisions and success checks agree. The character raster (20 px cells) and action grid (10 px) stay fixed.
- **Conditions:** x by 0, 5, 10, 15, 20 px; diagonal by (5,5) and (10,10) px. Every condition uses the same scenes.
- **Control:** 20 px is one whole character, so the text moves over by one column and is otherwise almost unchanged.

The released generator places gripper, goals and objects on multiples of 10 px. In training they therefore only sit at
0 or 10 px within a character. Shifts of 5 and 15 px create offsets the models were not trained on; 10 and 20 px do not.
Obstacles are placed at arbitrary whole pixels.

## Reproduce

Python 3.12. The 0.6B runs used Transformers in float32 on CPU; the 4B runs used vLLM 0.36.0 in bf16 on GPU.

```bash
export ROOT=/path/to/root ASCII_VLA_DIAG=/path/to/root/data/diag/diagnostics
bash setup.sh $ROOT && . $ROOT/venv/bin/activate
python code/make_scenes.py reachable-simple 10000 10999 $ROOT/data/scenes_reachable-simple.pkl
python code/run_eval.py --root $ROOT --fmt multi --shard 50 --bs 8 --models Qwen3-0.6B
python code/run_eval.py --root $ROOT --fmt multi --shard 50 --models Qwen3-4B --backend vllm   # needs vLLM installed
python code/analyse.py main $ROOT main results
python code/figure.py results figures/shift
```

`--fmt multi` is the prompt layout of the released training data. `slurm/worker.sh` is an example for running many workers at
once. `results/episodes.csv.gz` holds every episode: outcome, reason and full action sequence.

## Licence

MIT, for the code and results in this repository. The simulator, models and data that `setup.sh` downloads belong to their
authors and are not covered.
