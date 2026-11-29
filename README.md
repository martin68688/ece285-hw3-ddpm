# DDPM on histopathology images (ECE 285 Homework 3)

A denoising diffusion probabilistic model (DDPM) written in PyTorch, trained on the Histopathology folder of the
Kaggle dataset [rushilprajapati/data-final](https://www.kaggle.com/datasets/rushilprajapati/data-final)
(5,179 patches) at 64x64, and evaluated with PyTorch-Ignite's `FID` and `InceptionScore`.

| File | Purpose |
|---|---|
| `ddpm.py` | U-Net noise predictor, linear beta schedule, training loss and ancestral sampling |
| `data.py` | RGB / resize / center-crop preprocessing, cached as one uint8 tensor |
| `train.py` | Training loop with EMA, loss logging, fixed-seed EMA samples every 5,000 steps |
| `metrics.py` | IS and FID with the Ignite blog's PIL resize (Ignite default 1000-d and 2048-d pool3) |
| `evaluate.py` | IS / FID of 2,589 generated images vs. one half of the real images, plus a real-vs-real reference |
| `make_figures.py` | Figures and `summary.json` used in the report |

```bash
pip install -r requirements.txt
kaggle datasets download -d rushilprajapati/data-final && unzip data-final.zip
python data.py --root data/Histopathology --out cache/histo_64.pt
python train.py --cache cache/histo_64.pt --out runs/ddpm --steps 25000
python evaluate.py --run runs/ddpm --weights model
python evaluate.py --run runs/ddpm --weights ema
python make_figures.py --run runs/ddpm --cache cache/histo_64.pt --out figures
```

The reported run used one A100 (40 GB): about 2 hours of training and 35 minutes per evaluation.

With only 25,000 steps, the EMA copy of the weights (decay 0.9999) still holds about 8% of the random
initialization and gives poor samples (pool3 FID 132.4). The raw weights are used as the final model
(pool3 FID 43.6; two halves of the real data give 8.9).

Logs are in `logs/`, metrics and training history in `runs/ddpm/`, and figures in `figures/`.
Data and model weights are not included.
