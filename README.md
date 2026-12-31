# DEAF-Net:Dual-Domain Enhanced Adaptive Fusion Network for UAV Visible–Infrared Object Detection
## Datasets
Our experiments are conducted on two public RGB-Infrared (RGB-IR) object detection datasets: **DroneVehicle** and **VEDAI**. Both datasets can be downloaded from the official websites below.

### 1. DroneVehicle

- **Official Repository:** [https://github.com/VisDrone/DroneVehicle](https://github.com/VisDrone/DroneVehicle)
- **Description:** A large-scale UAV-based RGB-Infrared vehicle detection dataset containing aligned visible and thermal infrared image pairs with oriented bounding box annotations.
- **Download:** Please follow the instructions in the official repository to download the dataset.
- 
### 2. VEDAI

- **Official Website:** [https://downloads.greyc.fr/vedai/](https://downloads.greyc.fr/vedai/)
- **Description:** A benchmark dataset for vehicle detection in aerial imagery, providing both visible and infrared modalities with oriented annotations.
- **Download:** Directly download the dataset from the official website via the link above.

## Environment
CUDA       == 12.1
PyTorch    == 2.5.1
mmcv       == 2.1.0
mmdet      == 3.3.0
mmengine   == 0.10.7
numpy      == 1.26.4

## Run

### 1. Train

```bash
python ./tools/train.py ${CONFIG_FILE}
```

### 2. Test

```bash
python ./tools/test.py ${CONFIG_FILE} ${CHECKPOINT}
```
## Acknowledgment

This project is developed based on [MMRotate](https://github.com/open-mmlab/mmrotate). We sincerely thank the authors for their outstanding open-source contributions.

## Citation

Please cite our work if you find our work and codes helpful for your research.

```bibtex
@article{weng2026deaf,
  title={DEAF-Net: Dual-Domain Enhanced Adaptive Fusion Network for UAV Visible--Infrared Object Detection},
  author={Weng, Qian and Zhang, Yu and Huang, Xiansheng and Deng, Liming and Lin, Jiawen},
  journal={Remote Sensing},
  volume={18},
  number={13},
  pages={2241},
  year={2026},
  publisher={MDPI}
}
```
