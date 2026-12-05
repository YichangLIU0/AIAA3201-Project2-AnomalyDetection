# Part 3 train-only validation

This directory contains the frozen validation manifest, per-image scores at 448 and 672, and aggregate and per-run results for threshold, layer, and scale experiments. It covers six VisA categories, 1/2/4/8 shots, and seeds 0/1/2.

Reference images, 20 normal calibration images per category, development images, and held-out validation images are disjoint. All source images come from the official normal-training split. False positives count real normal images. False negatives count synthetic scratches, spots, and CutPaste changes, so they measure performance on synthetic defects. The official test split did not enter this validation run. Reported counts sum decisions over categories, shots, and seeds.

- `validation_manifest.json` records the partitions, hashes, synthetic recipes, and selection criterion.
- `threshold_validation.json`, `layers_validation.json`, and `scale_validation.json` report development and held-out validation results. The official Part 2 comparison uses its 448 scoring and a P95 alarm threshold.
- The per-category score files contain the ordered image metadata and scores used to reproduce the summaries.

The development criterion selects the fewest misses among configurations with no more false positives than the Part 2 baseline. Held-out validation results provide a separate check on that selection.
