<<<<<<< HEAD
# Road Obstacle Detection and Distance Estimation

### ERIC Robotics — Machine Learning Technical Assignment

## 1. Project Overview

This project implements a computer vision pipeline for road obstacle detection, monocular distance estimation, model optimization and real-time inference benchmarking.

The system detects three object categories:

- Traffic cones
- Barriers
- Stop signs

The implementation uses Ultralytics YOLO, PyTorch, OpenCV and NVIDIA TensorRT.

## 2. Dataset Preparation

The following datasets were utilized:

- BDD100K YOLO Dataset
- Obstacle Detection Dataset (ROD)
- Road Sign Detection Dataset

The supplementary datasets were converted into a unified YOLO annotation format.

| Split | Images |
|---|---:|
| Training | 419 |
| Validation | 136 |
| Testing | 121 |
| Total | 676 |

Traffic barrels and guardrails were mapped to the barrier category. Stop sign annotations were extracted from the road sign dataset.

BDD100K was used for qualitative cross-dataset inference because the available annotations did not explicitly distinguish the three target classes.

## 3. Model Training

YOLOv8n and YOLO11n were fine-tuned using pretrained weights on an NVIDIA Tesla T4 GPU through Kaggle.

Training configuration:

- Epochs: 30
- Image size: 640 × 640
- Batch size: 16
- Optimizer: AdamW
- Initial learning rate: 0.0005

## 4. Detection Performance

| Metric | YOLOv8n | YOLO11n |
|---|---:|---:|
| Parameters | 3,138,489 | 2,605,369 |
| Precision | 87.25% | 87.84% |
| Recall | 71.66% | 72.05% |
| mAP@50 | 73.69% | 74.52% |
| mAP@50–95 | 59.62% | 62.96% |
| Model size | 6.51 MB | 5.50 MB |

YOLO11n achieved improved detection accuracy while reducing parameter count and checkpoint size.

![Detection Results](detection_results.png)

## 5. Monocular Distance Estimation

Object distance is estimated using the pinhole camera model:

`Z = (f × H) / h`

Where:

- Z: Estimated distance in metres
- f: Focal length in pixels
- H: Assumed physical object height
- h: Bounding box height in pixels

Assumed object heights:

| Object | Height |
|---|---:|
| Traffic cone | 0.70 m |
| Barrier | 1.00 m |
| Stop sign | 0.75 m |

The pipeline processed 121 test images and generated distance estimates for 119 predicted objects.

The results are approximate because calibrated camera parameters and ground-truth object distances were unavailable.

![Distance Estimation](distance_visualization.png)

## 6. Model Optimization

The YOLOv8n model was optimized using:

- TensorRT FP16 inference
- TensorRT INT8 quantization
- 30% global unstructured magnitude-based convolutional weight pruning

### Quantization Accuracy

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| FP32 | 87.25% | 71.66% | 73.69% | 59.62% |
| FP16 | 86.24% | 71.13% | 73.17% | 58.53% |
| INT8 | 86.79% | 70.60% | 72.55% | 58.15% |

INT8 quantization achieved a substantial inference speed improvement with a relatively small reduction in detection accuracy.

## 7. Performance Benchmarking

Benchmarking was performed using 50 images, batch size one, warm-up iterations and GPU synchronization.

| Model | Device | Latency (ms) | FPS |
|---|---|---:|---:|
| FP32 | CPU | 90.08 | 11.10 |
| FP32 | GPU | 10.36 | 96.51 |
| FP16 | GPU | 3.62 | 276.21 |
| INT8 | GPU | 3.58 | 278.96 |
| Pruned 30% | CPU | 91.04 | 10.98 |
| Pruned 30% | GPU | 10.21 | 97.92 |
| YOLOv8n | CPU | 88.96 | 11.24 |
| YOLOv8n | GPU | 9.77 | 102.35 |
| YOLO11n | CPU | 80.71 | 12.39 |
| YOLO11n | GPU | 11.55 | 86.54 |

TensorRT INT8 achieved approximately 2.89 times the throughput of the initial PyTorch GPU benchmark.

Unstructured pruning introduced weight sparsity but did not produce a substantial inference speed improvement on the evaluated hardware.

## 8. Additional Computer Vision Experiments

The following algorithms were implemented using OpenCV:

### Epipolar Geometry

Fundamental matrix estimation using corresponding points and RANSAC.

### Stereo Disparity and Depth Estimation

Stereo Semi-Global Block Matching was used to calculate disparity and estimate depth using:

`Z = fB / d`

### Homography

SIFT feature extraction, feature matching and RANSAC-based homography estimation were implemented.

### Optical Flow

Lucas–Kanade optical flow was used to estimate feature displacement between transformed image pairs.

These experiments use controlled synthetic transformations to demonstrate algorithm functionality.

## 9. BDD100K Cross-Dataset Inference

The trained detector was applied to BDD100K road scenes to demonstrate qualitative cross-dataset performance.

![BDD100K Results](bdd_visualization.png)

## 10. Repository Structure

- `src/` — Supporting Python scripts
- `models/` — Trained and optimized models
- `results/` — Detection, distance and geometry outputs
- `training/` — Training artifacts
- `data.yaml` — Dataset configuration
- `benchmark_results.csv` — Performance measurements
- `optimization_accuracy.csv` — Quantization accuracy
- `architecture_comparison.csv` — Architecture comparison
- `test_metrics.json` — Test evaluation metrics
- `requirements.txt` — Python dependencies

## 11. Installation

Create a Python virtual environment and install the dependencies:

```bash
python -m venv venv
pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies.

The experiments were conducted in Kaggle with GPU acceleration. Dataset paths must be updated for local execution.

TensorRT inference requires a compatible NVIDIA GPU, CUDA and TensorRT installation. Serialized TensorRT engines may need to be rebuilt for different hardware and software environments.

## 12. Limitations and Future Improvements

- Monocular distance estimates rely on assumed object dimensions and camera field of view.
- Real-world distance accuracy requires camera calibration and ground-truth measurements.
- BDD100K was used for inference rather than fine-tuning.
- Barrier detection requires additional representative training examples.
- Related video frames may introduce dataset split correlations.
- Stereo and motion experiments use synthetic transformations rather than calibrated real-world sequences.
- INT8 calibration split independence requires further verification.
- Unstructured pruning does not guarantee computational acceleration.

Future work includes calibrated stereo vision, improved dataset diversity, temporal object tracking and deployment on embedded robotic hardware.

## 13. Conclusion

The project demonstrates road obstacle detection, approximate distance estimation, lightweight architecture comparison, model optimization and computer vision geometry.

TensorRT optimization achieved nearly 279 FPS on the evaluated GPU, demonstrating the potential for real-time robotic perception applications.

## 14. Author and Contact

**Name:** [Your full name]

**Email:** [Your email address]

**Phone:** [Your phone number]

**GitHub:** [Your GitHub username]
=======
# ERIC-Robotics-ML-Assignment
>>>>>>> ff94ed0f3ff738b75b384a0192fa24f479b69591
