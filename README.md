# Breast cancer risk from two mammography views with hypercomplex networks

<p align="center">
  <img src="docs/media/validation_cases.gif" width="820" alt="Four CBIS-DDSM validation cases with the biopsy result and the malignancy probability of ResNet-18 and of the hypercomplex PHResNet-18"/>
</p>

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hypercomplex](https://img.shields.io/badge/PHC_layers-n%20%3D%202-6A4CE2)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM%20·%20SHAP%20·%20LIME-555555)
![Tests](https://img.shields.io/badge/tests-5%20passed-2E7D32)
![License](https://img.shields.io/badge/license-Apache--2.0-blue)

A radiologist never reads one mammogram alone. The **CC** (top-down) and **MLO** (oblique) views of the same breast are compared, and so are the two breasts. A standard CNN that receives the views as separate channels has to learn those relations from scratch.

This course project at Sapienza University of Rome (2025) builds **parameterized hypercomplex networks (PHC, n = 2)**. Every filter is a sum of Kronecker products shared across the two views, so the relations between views are built into the weights, and each layer needs half the parameters of its real-valued counterpart. We trained them on CBIS-DDSM to tell malignant from benign findings from the two views of a breast. We then added attention maps from a patch-based network as extra input channels, and four-view variants for both breasts.

## 🧠 What we built

```mermaid
flowchart LR
    CC[CC view] --> S[2-channel input]
    MLO[MLO view] --> S
    S --> E["PHResNet-18 / 50 encoder<br/>(PHC, n = 2, pre-trained on CBIS patches)"]
    S -. optional .-> P["PatchConvNet<br/>attention map"] -.-> E
    E --> R["2 PH refiner blocks"] --> C["PHM linear<br/>benign / malignant"]
```

- **Baselines**: ResNet-18 and ResNet-50 written from scratch, the two views as two input channels.
- **PHResNet-18 / 50 with refiner**: hypercomplex encoders pre-trained on 5-class CBIS patches. They are then frozen, and two hypercomplex refiner blocks and a PHM classifier are trained on the whole images. The design follows Lopez et al., *Multi-view hypercomplex learning for breast cancer screening* (2022).
- **Attention maps**: a PatchConvNet with attention pooling, trained on the images, produces a map per pair. The map is added as two extra input channels, following Lopez et al., *Attention-map augmentation for hypercomplex breast cancer classification* (2023).
- **Four views, both breasts**: PHYBOnet (a shared bottleneck at patient level) and PHYSEnet (a shared encoder, one head per breast), trained on INbreast with focal loss and class-aware augmentation.
- **Explanations**: Grad-CAM, SHAP and LIME on the two-view networks.

## 📊 Results, measured again

All numbers below are new. The notebook kept no outputs, and its test set turned out to be part of the training set (see [Fixes](#️-fixes)). I re-ran every trained network from the team's Drive weights on the **CBIS-DDSM validation split**: 253 CC + MLO pairs, 149 malignant. This split was used for early stopping but never to fit weights, so the numbers are slightly optimistic. There is no third, untouched split in these data.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/roc_dark.png">
    <img src="docs/media/roc_light.png" width="560" alt="ROC curves of ResNet-18, ResNet-50 and PHResNet-18 with and without attention maps"/>
  </picture>
</p>

| Network | Parameters | Accuracy | AUC (95 % CI) | Avg. precision | Sensitivity | Specificity |
|---|---|---|---|---|---|---|
| ResNet-18 | 11.2 M | 65.2 % | 0.71 (0.65-0.77) | 0.79 | 76.5 % | 49.0 % |
| ResNet-50 | 23.5 M | 62.5 % | 0.73 (0.66-0.79) | 0.81 | 77.9 % | 40.4 % |
| **PHResNet-18 + refiner** | 10.3 M | **70.8 %** | **0.74** (0.68-0.80) | 0.81 | **83.9 %** | 51.9 % |
| PHResNet-50 + refiner | 87.3 M | 67.6 % | 0.74 (0.67-0.80) | **0.82** | 71.1 % | **62.5 %** |
| PHResNet-18 + refiner + attention maps | 10.3 M | 64.4 % | 0.71 | 0.79 | 69.8 % | 56.7 % |
| PHResNet-50 + refiner + attention maps | 87.3 M | 62.8 % | 0.70 | 0.77 | 57.0 % | 71.2 % |

<sub>Threshold 0.5. Confidence intervals from 2,000 bootstrap resamples of the 253 pairs. The PHResNet-50 refiner works on 2048 features, which is where most of its parameters are.</sub>

- **The hypercomplex network is the best two-view model, by a small margin.** PHResNet-18 with refiner has the highest accuracy and sensitivity and the best AUC, with fewer parameters than ResNet-18. Its AUC is 0.03 above ResNet-18, but the bootstrap interval of that gap (-0.02 to +0.08) includes zero: with 253 pairs the difference is within the noise.
- **The attention maps did not help.** With them, AUC drops to 0.71 and 0.70. The report expected the opposite, as in the paper; the maps we generated turned out to be misaligned (see the next section).
- **The four-view networks were not evaluated:** INbreast offers too few patients with both breasts and a malignant finding to build a meaningful test, as the report already said.

## 🔍 What the networks look at

I fixed the explanation code (see below) and ran Grad-CAM on the **trained** PHResNet-18 with refiner. The result changes the reading of the scores above.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/gradcam_dark.png">
    <img src="docs/media/gradcam_light.png" width="900" alt="Grad-CAM maps of the trained network concentrated on image borders, the skin line and film labels"/>
  </picture>
</p>

- **The brightest areas are image borders, the skin line and film labels, not the tissue.** This holds even when the prediction is right with 0.97 confidence. Part of the AUC probably comes from acquisition artefacts that differ between cases: scanner, film or hospital. This is a known risk with digitised film mammograms, and one reason the published results use lesion-level crops and careful preprocessing.
- The PatchConvNet attention maps show the same pattern: they follow the skin line.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/attention_split_dark.png">
    <img src="docs/media/attention_split_light.png" width="900" alt="Attention map halves stretched over the views compared with the whole map"/>
  </picture>
</p>

The two views enter PatchConvNet as two channels of one image, so its attention map covers both at once. The code split that map into a top and a bottom half, called them "CC" and "MLO", and stretched each half over the whole image. **The maps the networks were trained with are therefore not aligned with the anatomy**, as the two middle panels show. In addition, the maps were saved with a colour map and read back through its red channel, which does not grow monotonically with attention. I left this behaviour in place, because the trained weights depend on it. Fixing it means generating whole, single-channel maps and retraining.

## 🧪 Removing the shortcut: training on the breast only

To see what is left when the shortcut is gone, I masked everything outside the breast: the largest bright component of
each view, after removing a thin frame, with holes filled. Film labels, borders and scanner strips disappear. I then
retrained the networks with the notebook's recipe ([`scripts/retrain_masked.py`](scripts/retrain_masked.py); vertical
flips added) and measured them on the masked validation pairs.

| Network | Images | AUC | Accuracy | Grad-CAM inside the breast |
|---|---|---|---|---|
| PHResNet-18 + refiner | original | 0.74 | 70.8 % | 28 % |
| PHResNet-18 + refiner | **breast only** | **0.66** | 63.6 % | **41 %** |
| ResNet-18 | breast only | 0.63 | 60.5 % | - |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/gradcam_masked_dark.png">
    <img src="docs/media/gradcam_masked_light.png" width="900" alt="Grad-CAM of the network trained on original images and of the network trained on breast-only images"/>
  </picture>
</p>

- **About 0.08 of AUC came from outside the breast.** On breast-only images the hypercomplex network still beats
  ResNet-18 (0.66 against 0.63): that gap is the part that comes from the tissue.
- **Grad-CAM moves into the breast**: the share of the activation inside it, skin line excluded, goes from 28 % to 41 %.
  The rest sits on the skin line and on the straight edge where the breast meets the image border, so the network
  still uses shape cues. Lesion-level labels (the CBIS-DDSM ROI masks, not in these splits) would be the next step.
- **Attention maps.** A PatchConvNet retrained on the masked images did not learn (AUC 0.57, every case called
  malignant), so its maps carry no information and the attention variant was not retrained. The map generation is
  fixed in [`scripts/retrain_masked.py`](scripts/retrain_masked.py): one whole map per pair, single channel, given to
  both views.

## 🛠️ Fixes

Each fix is its own commit; the tests in `tests/` fail on the old code.

1. **The test set was part of the training set.** The notebook tested on `dataset_mass/train`. I compared the pairs pixel by pixel: **all 509 of them are also in `dataset_images/train`**, the training set of every two-view network. Its attention maps were also looked up by index in another split. The notebook now tests on `dataset_images/val`. `scripts/evaluate.py --overlap` repeats the check.

   On those training pairs ResNet-18 scores **AUC 0.89 instead of 0.71**, and PHResNet-18 **0.85 instead of 0.74**: the old test inflated every number and even reversed the ranking of the two networks.
2. **The explanations explained another network.**
   - The Grad-CAM cell built a bare `HCResNet18` and loaded the trained PHResNet-with-refiner weights into it. `load_weights` silently skipped every tensor whose name or shape did not match, so **only 3 of 161 tensors were loaded** and the maps came from a random network.
   - The LIME cell loaded attention-map weights (4 input channels) into a 2-channel model, so its first layer stayed random.

   Loading is now strict. A new `RefinerCAM` takes the maps after the last refiner block of the trained network, and both cells use the matching weights.

   LIME also explained the wrong thing: its classifier returned logits divided by 2 instead of probabilities, and the
   superpixels were computed on CC and MLO stacked as channels, so hiding one superpixel hid unrelated regions of the
   two views. The views are now laid side by side, each with its own superpixels, and the model returns probabilities.
3. **The hypercomplex layers crashed without a GPU.** `self.cuda = True` replaced `nn.Module.cuda` and moved every weight to the GPU. The weights now follow the module's device, so everything above ran on a laptop CPU.
4. **Smaller ones.** The dataset script had a default path under `~/Desktop` and messages in Italian. `requirements.txt` was saved as UTF-16 and missed `xlrd`, needed to read `INbreast.xls`.

## 🗂️ Repository layout

```
src/
  main.ipynb        datasets, pre-training, training, tests, SHAP / LIME / Grad-CAM
  dataset.py        CBIS-DDSM .pt splits and INbreast DICOMs -> PNG pairs; dataset classes, class-aware augmentation
  baselines.py      ResNet-18 / 50 from scratch
  HCbaselines.py    PHC convolutions, PHM linear layers, encoders, refiner, bottleneck and heads
  networks.py       PHResNet-18 / 50, PHResNet with refiner, PHYBOnet, PHYSEnet, PatchConvNet, Grad-CAM wrappers
  train.py          trainers with early stopping, two-view and four-view testers and metrics
  utils.py          plots, logs, attention-map generation, SHAP, LIME, Grad-CAM helpers
scripts/evaluate.py validation metrics of every network, overlap check of the old test set
tests/              PHC layers on CPU, strict weight loading, Grad-CAM wrapper, LIME on two views
scripts/retrain_masked.py  breast masks, retraining on breast-only images, aligned attention maps, Grad-CAM share
```

## ▶️ Run it

```bash
./install.sh --cpu          # or ./install.sh for the CUDA wheels
source .venv/bin/activate
python -m pytest tests
```

The datasets and weights are on the team's Google Drive (`torch_saved/` and the weights tables of the [original repository](https://github.com/DaniPet02/nn-hw)). Place them as `torch_saved/` and `models_weights/<NET>/{pretrain,train}/best_model*.pth`, then:

```bash
python scripts/evaluate.py              # every network on the validation split (CPU: about an hour with attention maps)
python scripts/evaluate.py --overlap    # how many pairs of the old test set are training pairs
python src/dataset.py --out-dir dataset_images --type calc_mass   # PNG pairs for the notebook
```

## 👥 My contribution

Team project. I worked across the whole pipeline:
- data processing (CBIS-DDSM and INbreast);
- the hypercomplex four-view networks;
- the attention-map pipeline;
- training and evaluation;
- the main notebook.

This repository is a curated copy of the team repository, with a readable history. The fixes, the re-measured results and the explanation analysis are new.

## 🙏 Credits

- **Federico Urbini**, **Daniele Petrini**, **Filippo Casini**.
- Course project, Sapienza University of Rome.
- **Data:**
  - **CBIS-DDSM.** Lee, Gimenez, Hoogi, Rubin, *Curated Breast Imaging Subset of DDSM*, The Cancer Imaging Archive, 2016 ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). The images in this README come from its validation split.
  - **INbreast.** Moreira et al., 2012, used under its own licence; no INbreast image is shown here.
- **Methods:**
  - E. Lopez, E. Grassucci, D. Comminiello, *Multi-view hypercomplex learning for breast cancer screening*, [arXiv:2204.05798](https://arxiv.org/abs/2204.05798), and the [PHBreast](https://github.com/ispamm/PHBreast) code, whose preprocessed CBIS-DDSM splits we used;
  - E. Lopez, F. Betello, F. Carmignani, E. Grassucci, D. Comminiello, *Attention-map augmentation for hypercomplex breast cancer classification*, [arXiv:2310.07633](https://arxiv.org/abs/2310.07633);
  - He et al., *Deep residual learning for image recognition*, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).
- Apache-2.0 licence, as the original repository.
