# Geometry-Aware Appearance Learning for Generalized Gaze Estimation

Official implementation of the paper "Geometry-Aware Appearance Learning for
Generalized Gaze Estimation" (*2025 IEEE SPL*).

![框架图](./assets/fig1.png)

## Results

### Visualized Predicted Results

![框架图](./assets/fig2.png)

### In-Domain Evaluation

![框架图](./assets/fig3.png)

### Cross-Domain Evaluation

![框架图](./assets/fig4.png)

## Installation

We provide two separate installation environments:

1. Training and testing
2. 3DMM fitting
   Create them using the provided requirement files:

```
# Training environment
conda create -n gaze_train python=3.8
conda activate gaze_train
pip install -r requirements.txt

# 3DMM fitting environment
conda create -n gaze_flame python=3.9
conda activate gaze_flame
pip install -r requirements_flame.txt
```

## Training

The pipeine consists of two main steps:

1. Prepare the data and perform 3DMM fitting.
2. Run training and evaluation.

For convenience, we provide a shell script to run MPIIFaceGaze leave-one-person out evaluation:

```
bash train.sh
```

This script will automatically train and test the model across subjects.

## 3DMM Fitting

To perform single-image 3DMM fitting, run:

```
python photometric_fitting.py
```

To be noted, you should change the 'input_folder' to your data root.

## Citation

if our work assits your research, feel free to give us a star or cite us using:

```
@article{Zhou2025GeometryAwareAL,
  author={Zhou, Siyuan and Tan, Qida and Du, Wenchao and Chen, Hu and Yang, Hongyu},
  journal={IEEE Signal Processing Letters}, 
  title={Geometry-Aware Appearance Learning for Generalized Gaze Estimation}, 
  year={2025},
  volume={32},
  number={},
  pages={4189-4193},
  doi={10.1109/LSP.2025.3615071}
}
@INPROCEEDINGS{11084621,
  author={Zhou, Siyuan and Tan, Qida and Du, Wenchao and Chen, Hu and Yang, Hongyu},
  booktitle={2025 IEEE International Conference on Image Processing (ICIP)}, 
  title={Learning Geometry-Aware Representation for Gaze Estimation}, 
  year={2025},
  pages={1930-1935},
  doi={10.1109/ICIP55913.2025.11084621}
}
```
