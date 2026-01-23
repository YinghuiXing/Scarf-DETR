# Scarf-DETR: Infrared-Visible Object Detection for Modality-Missing Scenarios

[简体中文](README.zh.md) | [English](README.md)



**Scarf-DETR** is a robust detection framework designed for infrared-visible object detection (IVOD) tasks, addressing the **Modality-Missing** problem that may occur in practical deployments. Existing multimodal detectors are typically trained under the assumption of complete modalities, and their performance drops sharply when encountering modality missing. Scarf-DETR achieves **adaptive compatibility for single-modal/bimodal inputs** without significantly increasing the number of parameters by introducing a "plug-and-play" neck module and a simple training strategy.

<div align="center">
<img src="docs/Scarf-DETR_overview.png" width="800" alt="Scarf-DETR Architecture Diagram"/>
</div>

### ✨ Core Features

* **Scarf Neck Module:** A modality-agnostic fusion module. When modalities are complete, it handles cross-modal feature interaction; when a modality is missing, it automatically degrades to a single-modal feature enhancement module, ensuring the continuity of feature extraction.
* **Pseudo Modality Dropout Training:** A simple and efficient training strategy. By randomly "dropping" one modality's input during training, the model is forced to learn robust single-modal feature representations, overcoming over-dependence on bimodal complementary information.
* **Architecture Compatibility:** Built on MMDetection, it can be easily integrated into existing DETR series (such as Align-DETR, Deformable-DETR) or other detectors.

## 📊 Main Results


We validated the effectiveness of the Scarf-DETR method on multiple mainstream Transformer-based object detectors. As shown in the table below, the Scarf module and training strategy demonstrate excellent generalization ability (test results under Swin-S scale).

| Model | Modality Type | FLIR | FLIR-aligned | M$^3$FD | LLVIP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DINO** | Visible-only | 35.5 | 31.3 | 35.9 | 50.9 |
| | Infrared-only | 47.0 | 38.1 | 29.2 | 62.0 |
| **Scarf-DINO** | **Full-modality** | **48.1** | **41.2** | **41.4** | **66.6** |
| | Visible-only | 35.3 | 31.1 | 37.8 | 53.1 |
| | Infrared-only | 46.6 | 37.4 | 29.4 | 64.5 |
| | | | | | |
| **$\mathcal{H}$-DETR** | Visible-only | 34.1 | 29.2 | 34.3 | 51.2 |
| | Infrared-only | 45.6 | 37.0 | 28.3 | 61.4 |
| **Scarf-$\mathcal{H}$-DETR** | **Full-modality** | **47.2** | **39.7** | **39.9** | **65.3** |
| | Visible-only | 33.7 | 30.1 | 36.3 | 50.8 |
| | Infrared-only | 46.0 | 36.9 | 28.1 | 63.4 |
| | | | | | |
| **DDQ** | Visible-only | 37.7 | 31.2 | 40.6 | 51.1 |
| | Infrared-only | 48.5 | 39.1 | 31.6 | 62.6 |
| **Scarf-DDQ** | **Full-modality** | **49.4** | **43.0** | **45.0** | **66.8** |
| | Visible-only | 36.7 | 32.8 | 40.4 | 53.0 |
| | Infrared-only | 48.2 | 39.5 | 32.2 | 64.9 |
| | | | | | |
| **$\mathcal{C}$o-DETR** | Visible-only | 35.7 | 30.8 | 38.3 | 52.6 |
| | Infrared-only | 48.2 | 38.0 | 30.0 | 66.4 |
| **Scarf-$\mathcal{C}$o-DETR** | **Full-modality** | **49.7** | **44.6** | **44.2** | **67.9** |
| | Visible-only | 37.4 | 33.7 | 40.0 | 54.7 |
| | Infrared-only | 48.4 | 42.8 | 32.4 | 65.4 |
| | | | | | |
| **Align-DETR** | Visible-only | 38.3 | 30.8 | 38.4 | 52.5 |
| | Infrared-only | 48.9 | 38.1 | 30.2 | 64.4 |
| **Scarf-Align-DETR** | **Full-modality** | **50.1** | **42.9** | **44.0** | **67.9** |
| | Visible-only | 37.5 | 32.9 | 40.0 | 53.3 |
| | Infrared-only | 48.7 | 39.6 | 31.8 | 66.1 |


> **Note:** For more detailed experimental data and ablation study results, please refer to our paper.

## 🛠️ Installation Guide
This repository is implemented based on MMDetection.

Environment Requirements: Meet the installation requirements of MMDetection 3.3.0. Based on personal experience, it is recommended to install the exact same versions as below, and source installation is recommended.
```
mmcv==2.1.0        
mmdet==3.3.0           
mmengine==0.10.1
```


## 📂 Data Preparation

Please download the relevant datasets and organize the files according to the following directory structure (taking LLVIP as an example, the same applies to other datasets):

```
Scarf-DETR/
├── data/
│   ├── LLVIP/
        ├── annotations
        │   ├── train.json
        │   └── val.json
        ├── test (LLVIP has no test set, just a placeholder here)
        ├── train
        │   ├── inf
        │   │   └── 1.png
        │   └── vis
        │       └── 1.png
        └── val
            ├── inf
            │   └── 1.png
            └── vis
                └── 1.png
```
The data in the download links has been configured according to the above structure and can be used directly~
* **FLIR :** [Download here](https://drive.google.com/file/d/1WjhxYZdiF_XyjfCg-vqw-yZRWjUp7TLq/view?usp=sharing)
* **FLIR-aligned :** [Download here](https://drive.google.com/file/d/1621eVro8fDwsh3kaAGNN3yJHwDHHGKeB/view?usp=sharing)
* **M$^3$FD:** [Download here](https://drive.google.com/file/d/15HfLGuU2PH8aG89qT-7_6CEMQt9T1dt8/view?usp=sharing)
* **LLVIP:** [Download here](https://drive.google.com/file/d/12BYV85FtDhSFhv2AASRuv-_scVCetLAj/view?usp=sharing)

> Note: `m3fd_random` in the project is the DAMS-DETR segmentation method. This was an early naming mistake in the project and was not modified later.


## 🚄 Training & Testing
The training and testing methods are completely consistent with MMDetection.
#### Configuration Files
Configuration files for different datasets are provided in the `configs` directory. The subfolders 2025_01, 2025_02, and 2025_03 are related to Scarf-DETR. Other configuration files are for user reference.

#### Training & Testing Scripts
Startup scripts for the corresponding configuration files are provided in the `exp` directory. Simply run them with bash.

> Notes:
> 1. The project extensively uses absolute paths. Users must modify the corresponding absolute paths to their own paths.
> 2. To better use the code in this project, users must study the code in mmdet_custom and mmcv_custom.

## 🔗 Citation

If you find our work helpful for your research, please consider citing:

```bibtex
@inproceedings{yang2026modality,
  title={On Modality Incomplete Infrared-Visible Object Detection: An Architecture Compatibility Perspective},
  author={Yang, Shuo and Xing, Yinghui and Zhang, Shizhou and Niu, Zhilong},
  booktitle={Proceedings of the Workshop on Artificial Intelligence with Biased or Scarce Data (AIBSD), AAAI 2026},
  year={2026},
  address={Singapore}
}

```

## 🙏 Acknowledgements

This project is developed based on the open-source projects [MMDetection](https://github.com/open-mmlab/mmdetection) and [Align-DETR](https://www.google.com/search?q=https://github.com/zhiqinchen/AlignDETR). We thank the original authors for their outstanding contributions.