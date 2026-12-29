# CL_Replay_GEM

**PAI-SG Phase 11 `GEM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| GEM | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.962 | 5 / 5 |

## Method

120 stored images per task; the gradient is projected (dual QP) so that no past-task loss increases. Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Lopez-Paz & Ranzato, Gradient episodic memory for continual learning, NeurIPS 2017

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, task identity known (task-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_gem` | 0.962 | 0.900 | 0.910 | 0.744 -> 0.012 | pass |
| 778 | `cl_gem_s778` | 0.952 | 0.903 | 0.913 | 0.664 -> 0.021 | pass |
| 779 | `cl_gem_s779` | 0.960 | 0.884 | 0.894 | 0.721 -> 0.007 | pass |
| 780 | `cl_gem_s780` | 0.954 | 0.851 | 0.861 | 0.715 -> 0.009 | pass |
| 781 | `cl_gem_s781` | 0.947 | 0.776 | 0.785 | 0.779 -> 0.008 | pass |

All 5 finished seeds: mean 0.955, range 0.947 - 0.962 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| til | [0.9866, 0.9246, 0.9184, 0.9724, 0.9833, 0.9854] |
| cil | [0.0435, 0.1977, 0.4618, 0.7062, 0.811, 0.8992] |
| forgetting | 0.0213 |
| ref_forgetting | 0.0935 |
| scenario | TIL |
| ref_sequential | 0.9004 |
| epochs | 15 |
| train_min | 1.6 |
| peak_vram_gb | 0.74 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model gem --name cl_gem
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
