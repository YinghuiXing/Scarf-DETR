# Scarf-DETR: 面向模态缺失的红外-可见光目标检测

[简体中文](README.zh.md) | [English](README.md)



**Scarf-DETR** 是一个针对红外-可见光目标检测（IVOD）任务设计的鲁棒性检测框架，旨在解决实际部署中可能遇到的**模态缺失（Modality-Missing）**问题。现有的多模态检测器通常在模态完备的假设下训练，一旦遭遇模态缺失，性能会急剧下降。Scarf-DETR 通过引入“即插即用”的颈部模块和一种简单的训练策略，在不显著增加参数量的前提下，实现了**单模态/双模态输入的自适应兼容**。

<div align="center">
<img src="docs/Scarf-DETR_overview-zh.png" width="800" alt="Scarf-DETR 架构图"/>
</div>

### ✨ 核心特性

* **Scarf 颈部模块:** 一个模态无关的融合模块。在模态完备时，它负责跨模态特征交互；在模态缺失时，它自动退化为单模态特征增强模块，确保特征提取的连贯性。
* **伪模态丢弃训练:** 一种简单高效的训练策略。通过在训练过程中随机“丢弃”某一模态的输入，强制模型学习鲁棒的单模态特征表征，克服对双模态互补信息的过度依赖。
* **架构兼容性:** 基于 MMDetection 构建，可轻松集成到现有的 DETR 系列（如 Align-DETR, Deformable-DETR）或其他检测器中。

## 📊 主要结果


我们在多个基于 Transformer 的主流目标检测器上验证了 Scarf-DETR 方法的有效性。如下表所示，Scarf 模块和训练策略展现出了优异的泛化能力（Swin-S规模下的测试结果）。

| 模型 | 模态类型 | FLIR | FLIR-aligned | M$^3$FD | LLVIP |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DINO** | 仅可见光 | 35.5 | 31.3 | 35.9 | 50.9 |
| | 仅红外 | 47.0 | 38.1 | 29.2 | 62.0 |
| **Scarf-DINO** | **模态完备** | **48.1** | **41.2** | **41.4** | **66.6** |
| | 仅可见光 | 35.3 | 31.1 | 37.8 | 53.1 |
| | 仅红外 | 46.6 | 37.4 | 29.4 | 64.5 |
| | | | | | |
| **$\mathcal{H}$-DETR** | 仅可见光 | 34.1 | 29.2 | 34.3 | 51.2 |
| | 仅红外 | 45.6 | 37.0 | 28.3 | 61.4 |
| **Scarf-$\mathcal{H}$-DETR** | **模态完备** | **47.2** | **39.7** | **39.9** | **65.3** |
| | 仅可见光 | 33.7 | 30.1 | 36.3 | 50.8 |
| | 仅红外 | 46.0 | 36.9 | 28.1 | 63.4 |
| | | | | | |
| **DDQ** | 仅可见光 | 37.7 | 31.2 | 40.6 | 51.1 |
| | 仅红外 | 48.5 | 39.1 | 31.6 | 62.6 |
| **Scarf-DDQ** | **模态完备** | **49.4** | **43.0** | **45.0** | **66.8** |
| | 仅可见光 | 36.7 | 32.8 | 40.4 | 53.0 |
| | 仅红外 | 48.2 | 39.5 | 32.2 | 64.9 |
| | | | | | |
| **$\mathcal{C}$o-DETR** | 仅可见光 | 35.7 | 30.8 | 38.3 | 52.6 |
| | 仅红外 | 48.2 | 38.0 | 30.0 | 66.4 |
| **Scarf-$\mathcal{C}$o-DETR** | **模态完备** | **49.7** | **44.6** | **44.2** | **67.9** |
| | 仅可见光 | 37.4 | 33.7 | 40.0 | 54.7 |
| | 仅红外 | 48.4 | 42.8 | 32.4 | 65.4 |
| | | | | | |
| **Align-DETR** | 仅可见光 | 38.3 | 30.8 | 38.4 | 52.5 |
| | 仅红外 | 48.9 | 38.1 | 30.2 | 64.4 |
| **Scarf-Align-DETR** | **模态完备** | **50.1** | **42.9** | **44.0** | **67.9** |
| | 仅可见光 | 37.5 | 32.9 | 40.0 | 53.3 |
| | 仅红外 | 48.7 | 39.6 | 31.8 | 66.1 |


> **注：** 更多详细实验数据及消融实验结果，请参阅我们的论文。

## 🛠️ 安装指南
本仓库基于 MMDetection 实现。

环境要求 : 满足MMDetection 3.3.0的安装要求即可。根据个人使用经验，建议使用者安装和以下完全一致的版本，同时建议源码安装。
```
mmcv==2.1.0        
mmdet==3.3.0           
mmengine==0.10.1
```


## 📂 数据准备

请下载相关数据集，并按照以下目录结构组织文件（以LLVIP为例，其余数据集同理）：

```
Scarf-DETR/
├── data/
│   ├── LLVIP/
        ├── annotations
        │   ├── train.json
        │   └── val.json
        ├── test (LLVIP无test，这里仅作占位)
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
下载链接中的数据已经按照上述的结构配置好了，可以直接使用~
* **FLIR :** [点我下载](https://drive.google.com/file/d/1WjhxYZdiF_XyjfCg-vqw-yZRWjUp7TLq/view?usp=sharing)
* **FLIR-aligned :** [点我下载](https://drive.google.com/file/d/1621eVro8fDwsh3kaAGNN3yJHwDHHGKeB/view?usp=sharing)
* **M$^3$FD:** [点我下载](https://drive.google.com/file/d/15HfLGuU2PH8aG89qT-7_6CEMQt9T1dt8/view?usp=sharing)
* **LLVIP:** [点我下载](https://drive.google.com/file/d/12BYV85FtDhSFhv2AASRuv-_scVCetLAj/view?usp=sharing)

> 注意：项目中`m3fd_random`即为DAMS-DETR切分方法。此为本项目早期命名失误，后续没有修改。


## 🚄 训练&测试
训练和测试方法和MMDetection完全一致。
#### 配置文件
在 `configs` 目录下提供了不同数据集的配置文件。其中2025_01，2025_02和2025_03子文件夹和Scarf-DETR相关。其余配置文件供使用者参考。

#### 训练&测试脚本
在`exp`目录下提供了对应配置文件的启动脚本。直接使用bash运行即可。

> 注意：
> 1. 项目中大量使用了绝对路径，请使用者务必将对应的绝对路径修改为自己的路径。
> 2. 如果想更好使用本项目代码，请务必研读mmdet_custom和mmcv_custom中的代码。

## 🔗 引用

如果您觉得我们的工作对您的研究有帮助，请考虑引用：

```bibtex
@inproceedings{yang2026modality,
  title={On Modality Incomplete Infrared-Visible Object Detection: An Architecture Compatibility Perspective},
  author={Yang, Shuo and Xing, Yinghui and Zhang, Shizhou and Niu, Zhilong},
  booktitle={Proceedings of the Workshop on Artificial Intelligence with Biased or Scarce Data (AIBSD), AAAI 2026},
  year={2026},
  address={Singapore}
}

```

## 🙏 致谢

本项目基于开源项目 [MMDetection](https://github.com/open-mmlab/mmdetection) 和 [Align-DETR](https://www.google.com/search?q=https://github.com/zhiqinchen/AlignDETR) 开发，感谢原作者的卓越贡献。