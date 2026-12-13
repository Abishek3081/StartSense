# Evaluation benchmark
The MVTec AD bottle experiment used seed 42, 167 normal reference images, 42 normal validation images and 83 held-out test images (20 normal and 63 anomalous).
Patch-level memory achieved image-level AUROC 1.00, F1 0.9767, precision 0.9545, recall 1.00 and false-positive rate 0.15. Confusion counts were 17 true negatives, 3 false positives, 0 false negatives and 63 true positives. Global feature baseline AUROC was 0.9913 and F1 was 0.9688; it missed one defective test image. Perfect AUROC does not equal perfect classification accuracy.
The warmed Tesla T4 experiment reported median preprocessing and inference latency of 9.24 ms and P95 of 9.71 ms. It excluded disk loading, UI, network and cold start. The experiment is a single-category retrospective benchmark, not a production guarantee.

## Classification terminology

In this experiment, defective bottles are the positive class
and healthy bottles are the negative class.

- True positive: A defective bottle correctly flagged as anomalous.
- False positive: A healthy bottle incorrectly flagged as anomalous.
- True negative: A healthy bottle correctly classified as normal.
- False negative: A defective bottle incorrectly classified as normal.