# Single-image dehazing with PyTorch

**Advanced Python Programming · Zainab Javaid**

I trained the supplied seven-block attention network to restore detail in hazy photographs, then added colour calibration and local detail refinement. I selected the refinement on validation images before evaluating it on five held-out pairs.

[Open the original Colab notebook with saved outputs](ZAINAB_581293_DEHAZING_COLAB.ipynb) · [Browse the Python modules](code/)

## Final results

| Split | Image pairs | PSNR | SSIM |
|---|---:|---:|---:|
| Validation | 4 | 19.82 dB | 0.7052 |
| Held-out test | 5 | 23.05 dB | 0.8204 |

The calibrated model achieved 22.92 dB and 0.8160 SSIM on the same test pairs before local refinement. The improvement is small and the sample is limited. The baseline training log covers 39 epochs.

## Run the training code

Use a Python virtual environment. Supply paired O-HAZY images separately with hazy and GT subfolders in O-HAZY_train and O-HAZY_test. The training pipeline reserves four validation pairs and draws aligned 256 × 256 patches from 36 training pairs.

```bash
python -m pip install -r requirements.txt
python code/train.py --data_root ./data --net_file code/dehazing_network.py --epochs 39 --out_dir runs/baseline
```

The command starts a new training run. Metrics can differ from the original run. The original Colab notebook expects a separate submission archive for interactive reruns. The source modules can be used independently.

- [Data loading](code/dehaze_data.py) matches image pairs and prepares crops.
- [Supplied architecture](code/dehazing_network.py) applies channel and pixel attention.
- [Calibration](code/enhance.py) learns a residual colour correction.
- [Detail selection](code/ssim_refine.py) compares settings using validation SSIM.
- [Final test](code/test_refined.py) evaluates the selected setting.

Run each script with --help for its input arguments. Dataset files and trained checkpoints are excluded from this code release.
