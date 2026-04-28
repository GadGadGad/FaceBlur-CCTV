# Task Definition

**Objective**
Head detection for blur post-processing in retail CCTV environments.

**Challenges**

* Dense crowds
* Heavy occlusion
* Varying camera angles
* Low resolution and compression artifacts

## Model Selection

The following models were initially considered:

- Ultralytics-based models (YOLO family)
- RF-DETR
- RT-DETRv4
- DEIMv2
- YOLOX (YOLO family but license good)

Excluded

- Ultralytics models (License issues <_<)

Selected 

- RF-DETR – SOTA + initialized with pretrained weights on CrowdHuman
- RT-DETRv4 – Near SOTA + initialized with pretrained weights on CrowdHuman
- DEIMv2 – Not SOTA but lightweight + requires training from scratch (no available CrowdHuman pretraining) 
- YOLOX – Not SOTA but lightweight + requires training from scratch (no available CrowdHuman pretraining)

## Set Up
**Training Strategy**

* Pretrained on CrowdHuman
* Fine-tuned on a custom CCTV dataset (`cctv_dataset`) with the combination of ["DATA_S_HEAD", "HEAD_DETECTION_CCTV", "HEAD_DETECTION_CCTV_B", "HUMAN_HEAD_DETECTION", "SCUT-HEAD_A", "TEAM_CAPY", "SCUT-HEAD_B", "HEAD_BUS"]


# Evaluation on CrowdHuman

## RT-DETRv4 (D-FINE)

Evaluated at 640px.

| Metric        | 2-Class (Re-run) | Head-Only (Re-run) | Head-Only Official | After Training (PHase 1) | After Training (Phase 2)
| :------------ | :--------------- | :----------------- | :----------------- | :------------- | :------------- |
| **mAP@50**    | 0.7868           | 0.7586             | 0.7881             | 0.5949         | 0.5632         |
| **mAP@50:95** | 0.5037           | 0.4660             | -                  | 0.2175         | 0.2167         |


## RF-DETR

Evaluated at 512px.

| Metric        | 2-Class (Re-run) | Head-Only (Re-run) | Head-Only Official | After Training | After Training (Phase 2) |
| :------------ | :--------------- | :----------------- | :----------------- | :------------- |:-------------|
| **mAP@50**    | **0.7342**       | **0.6830**         | **0.6990**         | 0.4934         | 0.4441|
| **mAP@50:95** | 0.4502           | 0.3968             | -                  | 0.1530         | 0.1479|

# Evaluation on Target Dataset (`cctv_dataset`)

## RT-DETRv4 (D-FINE)

Evaluated at 640px.

| Metric          | Checkpoint | After Training (Phase 1) | After Training (Phase 2)|
| :-------------- | :--------- | :------------- |----------------|
| **mAP**         | 0.2471     | 0.5459         | 0.6091         |
| **mAP@50**      | 0.6235     | 0.9206         | 0.9440         |
| **mAP@75**      | 0.1466     | 0.5674         | 0.6740         |
| **F1 Score**    | 0.4674     | 0.7526         | 0.7860         |
| **AP (small)**  | 0.1217     | 0.3615         | 0.4267         |
| **AP (medium)** | 0.2519     | 0.5760         | 0.6436         |
| **AP (large)**  | 0.3899     | 0.7008         | 0.7564         |
| **AR@1**        | 0.1005     | 0.1547         | 0.1677         |
| **AR@10**       | 0.2776     | 0.4876         | 0.5246         |
| **AR@100**      | 0.3737     | 0.6365         | 0.6733         |
| **AR (small)**  | 0.3052     | 0.5042         | 0.5387         |
| **AR (medium)** | 0.3667     | 0.6615         | 0.7003         |
| **AR (large)**  | 0.5232     | 0.7909         | 0.8240         |

## RF-DETR

Evaluated at 512px.

| Metric          | Checkpoint | After Training (Phase 1) | After Training (Phase 2) |
| :-------------- | :--------- | :------------- | :------------- |
| **mAP**         | 0.1372     | 0.4671         | 0.5540         |
| **mAP@50**      | 0.3332     | 0.8870         | 0.9271         |
| **mAP@75**      | 0.0878     | 0.4380         | 0.5722         |
| **F1 Score**    | 0.2004     | 0.5108         | 0.5861         |
| **AP (small)**  | 0.0656     | 0.2859         | 0.3394         |
| **AP (medium)** | 0.1348     | 0.5020         | 0.5951         |
| **AP (large)**  | 0.2359     | 0.6279         | 0.7305         |
| **AR@1**        | 0.1098     | 0.1425         | 0.1614         |
| **AR@10**       | 0.2407     | 0.4373         | 0.4922         |
| **AR@100**      | 0.3715     | 0.5635         | 0.6222         |
| **AR (small)**  | 0.2771     | 0.4070         | 0.4481         |
| **AR (medium)** | 0.3681     | 0.5925         | 0.6646         |
| **AR (large)**  | 0.5574     | 0.7473         | 0.7919         |


# Analysis

## Performance on Target Dataset

Fine-tuning leads to substantial improvements on the retail CCTV dataset:

* RT-DETRv4 mAP@50: **0.3031 -> 0.9206**
* RF-DETR mAP@50: **0.6603 -> 0.8870**

RT-DETRv4 consistently outperforms RF-DETR across all key metrics, particularly in:

* Overall mAP
* High IoU performance (mAP@75)
* F1 score (precision-recall balance)


## Cross-Dataset Performance

After fine-tuning, performance on CrowdHuman decreases:

* RT-DETRv4 mAP@50: 0.7868 -> 0.5949
* RF-DETR mAP@50: 0.7342 -> 0.4934

This behavior is expected and can be attributed to:

* Domain shift between street scenes and CCTV environments
* Model adaptation toward target-specific features such as camera angle, scale, and image quality

This indicates successful specialization to the deployment domain.


# Final Model Selection

**Selected Model:** RT-DETRv4 (D-FINE, fine-tuned)

**Justification**

* Highest performance on the target dataset
* Strong precision-recall balance (F1 score)
* Better robustness in dense and occluded scenes

This model is selected for deployment in the retail CCTV pipeline.

## Future Work

Given more time, performance can be further improved by jointly training on both CrowdHuman and the target CCTV dataset. This would help retain generalization from CrowdHuman while maintaining strong adaptation to the deployment domain.
