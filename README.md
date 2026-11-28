# DAI-Net: Annotated and Executable Model
 
**Course:** CS 577 Deep Learning (Fall 2026)
**Team:** Goofy Goobers (Cyrus Gautam, Taylor Washington)
**Reference paper:** Du, Z., Shi, M., & Deng, J. (CVPR 2024). *Boosting Object Detection with Zero-Shot Day-Night Domain Adaptation*. [arXiv:2312.01220](https://arxiv.org/abs/2312.01220) | [Original repository](https://github.com/ZPDu/DAI-Net) (we pin commit `f9f78ff0234c8d756a9c3b5a0dcc5b1cdf495f81`)
 
## Project overview
 
Low light makes face detectors worse, because the photos carry less reliable visual features. DAI-Net addresses this with a Retinex-based approach: a frozen decomposition network splits each photo into reflectance and illumination, and the detector is trained to produce the same features for a well-lit photo and its darkened copy.
 
This repository is a miniature, annotated, executable version of DAI-Net for Colab (one T4 GPU). It reuses the researchers' code at the pinned commit, trains small versions of it, and tests four claims:
 
| Claim | What we test |
|---|---|
| C1 | Pipeline check: the researchers' released checkpoint scores well through our evaluation code. |
| C2 | DAI-Net beats a plain detector on real dark photos. |
| C3 | A plain detector trained naively on synthetic dark photos does worse (the paper's negative control). |
| C4 | The feature alignment loss $\mathcal{L}_{\text{mfa}}$ helps (DAI-Net with vs. without it). |
 
We also record three extra expectations (E1 to E3: the Dark-ISP trade-off, and whether DAI-Net and the dark-trained plain detector learn from scratch in 8 epochs, and after 16). See the report for their definitions and verdicts.
 
## Model architecture and mechanism
 
* **Input:** pairs of a well-lit photo and its darkened copy (made on the fly by the researchers' Dark ISP), shape $B \times 3 \times H \times W$.
* **Components:**
  * A frozen Retinex decomposition network (the researchers' pretrained `decomp.pth`) that splits each photo into reflectance and illumination maps.
  * A DSFD (VGG16) face detector.
  * A reflectance decoder branch (adds only 0.04 M parameters, 49.832 M in total against 49.793 M for the plain detector).
* **Training objective:** the detection loss, plus the researchers' Retinex and reconstruction terms, plus the feature alignment loss $\mathcal{L}_{\text{mfa}}$, a two-way KL divergence between well-lit and dark features (temperature 4, weight 0.1). Loss weights are the researchers' (`EQUAL_R` 0.01, `SMOOTH` 0.5, `RC` 0.001, `MC` 0.1).
## Model variants
 
All variants train on 800 WIDER FACE photos at batch size 2, seed 0.
 
| Variant | Setup |
|---|---|
| A | plain detector, well-lit photos, 8 epochs |
| B | full DAI-Net, 8 epochs |
| D | plain detector on Dark-ISP photos, 8 epochs |
| A-16, B-16, D-16 | A, B, D plus 8 more epochs |
| B-warm | DAI-Net, starting from A's weights, 8 dark epochs |
| C-warm | B-warm without feature alignment loss ($\mathcal{L}_{\text{mfa}}$) |
| D-warm | plain detector, starting from A, 8 dark epochs |
| REF | the researchers' released checkpoint (`DarkFaceZSDA.pth`), reference only |
 
B and D did not learn from scratch in our budget (AP50 about 0), so the "warm" variants, which are our change and not the paper's, are how C2 to C4 are tested. A-16 is their control. We did not train C from scratch.
 
## Evaluation
 
* **Metrics:** AP50 (IoU of at least 0.5) and mAP (IoU 0.5 to 0.95), computed with torchmetrics with up to 750 detections per image. These are not the official DARK FACE challenge scorer, so absolute numbers are not comparable with the paper.
* **Test sets (100 photos each):** well-lit WIDER FACE validation photos; the same photos darkened by the Dark ISP (not independent of the dark-trained models); and real dark photos drawn at random (fixed seed) from the 6,000 labeled DARK FACE photos. The real dark set is the fair test.
* **Uncertainty:** paired bootstrap 95% intervals over the test photos (real dark set, 1,000 resamples). They cover test-photo noise only, not training-seed noise (one seed per variant).
### Results (real dark photos, AP50)
 
| Model | Real dark AP50 [95% interval] | Well-lit AP50 |
|---|---|---|
| REF (released checkpoint) | 0.237 [0.194, 0.283] | 0.696 |
| A | 0.065 [0.036, 0.098] | 0.432 |
| A-16 | 0.082 [0.049, 0.121] | 0.508 |
| B-warm | 0.098 [0.064, 0.134] | 0.309 |
| C-warm | 0.096 [0.061, 0.131] | 0.342 |
| D-warm | 0.105 [0.069, 0.139] | 0.291 |
 
No paired difference among our models has a 95% interval that excludes 0 (for example B-warm minus A-16: +0.016 [-0.009, 0.040]). **Our small-scale runs therefore do not establish C2, C3 or C4**, and this does not show that the method fails: the released checkpoint reaches 0.237 on the same photos, more than twice our best model. The full tables, all paired differences and the limits of the miniaturization are in the report.
 
### Correctness checks (notebook section 3.9 and 5.1)
 
1. The researchers' files are checked against the pinned checkout by code, and the notebook stops if any file differs.
2. The Dark ISP darkens photos (mean pixel value 0.487 well-lit, 0.148 Dark-ISP, 0.037 real DARK FACE).
3. The Retinex decomposition behaves as expected (reconstruction error 0.0097; mean illumination 0.652 well-lit against 0.233 dark).
4. The released checkpoint scores 0.696 / 0.624 / 0.237 AP50 on the three test sets through our code, so inference and scoring work end to end.
### Compute cost (one T4)
 
DAI-Net takes about 1.95 times as long per iteration as the plain detector (1.333 against 0.683 s in controlled short runs) and 2.3 times the peak memory (6.41 against 2.77 GB). The feature alignment loss adds no measurable cost (B against C: 0.99 times). All nine full runs took about 28,600 s (nearly 8 hours) of GPU training.
 
## How to run
 
1. Open `Night_Detection.ipynb` in Colab with a T4 GPU.
2. Put these in Google Drive at the paths set in notebook sections 2 and 3:
   * [`decomp.pth`](https://drive.google.com/file/d/1MaRK-VZmjBvkm79E1G77vFccb_9GWrfG)
   * [`vgg16_reducedfc.pth`](https://drive.google.com/file/d/1whV71K42YYduOPjTTljBL8CB-Qs4Np6U)
   * [`DarkFaceZSDA.pth`](https://drive.google.com/file/d/1BdkYLGo7PExJEMFEjh28OeLP4U1Zyx30) (released checkpoint, for REF)
   * The [DARK FACE package](https://drive.google.com/file/d/10W3TDvEAlZfEt88hMxoEuRULr42bIV7s) (dataset page: [flyywh.github.io/CVPRW2019LowLight](https://flyywh.github.io/CVPRW2019LowLight))
   * Our trained weights are in this [Drive folder](https://drive.google.com/drive/folders/1i0DzkJ_so7p8hGMxXcUw_eE8K8Ibcq47), so training can be skipped.
3. Run the cells in order: setup, weights and data, the researchers' code with its tests (3.9), training and evaluation functions, the pipeline check (5.1), then the driver (section 6), which trains or reloads each variant, evaluates it on the three test sets, and prints the results, comparisons and run costs. It skips variants whose log already exists on Drive, so an interrupted session can be resumed by running the same cells again.
4. Sections 7.1 (short controlled cost runs) and 7.2 (bootstrap intervals) are run afterwards.
## Environment
 
Colab, Python 3.13, PyTorch 2.14.1 (CUDA 13.0), torchmetrics 1.9.0, one Tesla T4. The notebook installs the remaining packages (NumPy, OpenCV and others) in its setup cell.
 
## Repository structure
 
```
Night-Detection/
├── Night_Detection.ipynb     # Annotated, executable notebook (every cell carries a provenance label)
├── report.pdf                # Final report pdf
├── figures/                  # Figures used in the report
└── README.md                 # This file
```
 
## Team roles
 
* **Taylor Washington:** detector feature extraction and the feature alignment loss.
* **Cyrus Gautam:** synthetic image pairs, the frozen Retinex decomposition, and visualization.
* **Shared:** training, the ablation comparison, compute-cost measurement, and the report.

## Licenses and citations for external assets
 
We did not write the DAI-Net code, the model weights or the datasets. They belong to their researchers and are used here for coursework only; they are not redistributed in this repository, and our notebook downloads or loads them from their original sources.
 
* **DAI-Net code and weights** (`decomp.pth`, `DarkFaceZSDA.pth`): [ZPDu/DAI-Net](https://github.com/ZPDu/DAI-Net) at the pinned commit. We found no `LICENSE` file in the repository at that commit, so no reuse terms are stated; please do not reuse their code or weights beyond course evaluation without asking the researchers. Cite: Du, Shi, Deng, *Boosting Object Detection with Zero-Shot Day-Night Domain Adaptation*, CVPR 2024, pp. 12666-12676 ([arXiv:2312.01220](https://arxiv.org/abs/2312.01220)).
* **Code the researchers build on** (see their acknowledgements): [DSFD.pytorch](https://github.com/yxlijun/DSFD.pytorch), [RetinexNet_PyTorch](https://github.com/aasharma90/RetinexNet_PyTorch), [MAET](https://github.com/cuiziteng/ICCV_MAET) and [HLA-Face](https://github.com/daooshee/HLA-Face-Code). Their licenses apply to the parts of their code that the DAI-Net files contain.
* **`vgg16_reducedfc.pth`:** the researchers' VGG16 weights (ImageNet-pretrained, as linked in the DAI-Net README).
* **WIDER FACE** (training photos and the well-lit test set): Yang, Luo, Loy, Tang, *WIDER FACE: A Face Detection Benchmark*, CVPR 2016 ([arXiv:1511.06523](https://arxiv.org/abs/1511.06523)). See the dataset's own terms before reuse.
* **DARK FACE** (real dark test photos): Yang et al., *Advancing Image Understanding in Poor Visibility Environments: A Collective Benchmark Study*, IEEE TIP 2020, from [flyywh.github.io/CVPRW2019LowLight](https://flyywh.github.io/CVPRW2019LowLight). See the dataset page for its terms.
* **Software:** PyTorch, torchmetrics 1.9.0, NumPy and OpenCV, each under its own open-source license.
We have not checked the dataset license terms ourselves; confirm them before any use beyond this course.


## AI use
 
See the AI disclosure section of the report.
 
