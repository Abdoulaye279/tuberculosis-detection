# Tuberculosis Detection on Chest X-rays

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abdoulaye279/tuberculosis-detection/blob/main/TB_detection.ipynb)

This project trains neural networks to tell normal chest X-rays from X-rays of tuberculosis patients. It compares a small CNN trained from scratch with MobileNetV2 and DenseNet121, and checks how many patients the chosen model misses.

This is a course project. It must not be used for medical decisions.

## Dataset

**Tuberculosis (TB) Chest X-ray Database**, Kaggle: `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`

| Class | Images |
|---|---|
| Normal | 3500 |
| Tuberculosis | 700 |

The notebook downloads the data with `kagglehub`. Identical files are removed, then the images are split into 70% train, 15% validation and 15% test, with the same class proportions in each part.

## Results

The model and the threshold are chosen on the validation set (630 images, 105 tuberculosis), with a target of 95% sensitivity.

| Model (validation) | ROC-AUC | PR-AUC | Threshold | Sensitivity | Specificity |
|---|---|---|---|---|---|
| **DenseNet121** (chosen) | 0.999 | 0.996 | 0.584 | 95.2% | 99.6% |
| MobileNetV2 | 0.995 | 0.987 | 0.042 | 95.2% | 99.6% |
| Small CNN | 0.986 | 0.954 | 0.150 | 95.2% | 95.6% |

DenseNet121 is then measured once on the test set (630 images, 104 tuberculosis).

| Measure (test) | Value | 95% confidence interval |
|---|---|---|
| Sensitivity (patients found) | 96.2% (100 of 104) | 90.5% to 98.5% |
| Specificity (normal images recognised) | 99.8% (525 of 526) | 98.9% to 100% |
| Accuracy | 99.2% | 98.2% to 99.7% |
| ROC-AUC | 0.997 | |
| PR-AUC | 0.992 | |

A model that always answers "Normal" would already reach 83.5% accuracy, so sensitivity is the main measure.

**These scores are probably too optimistic.** A logistic regression that sees only the outer frame of each image reaches a ROC-AUC of 0.931. The two classes can be largely told apart with little information from the lungs, because they come mostly from different collections. An external test is needed before any clinical conclusion.

The first version of the project (frozen MobileNetV2, 150 × 150 pixels, threshold 0.5) found 70.5% of the patients, on a different test split.

## What the notebook does

1. Loads the data and removes identical files
2. Splits into train, validation and test
3. Trains a small CNN, MobileNetV2 and DenseNet121 with class weights
4. Fine-tunes the last 30 layers of the two pretrained models
5. Chooses the model and the decision threshold on the validation set, with a target of 95% sensitivity
6. Measures the chosen model once on the test set: sensitivity, specificity, confidence intervals, ROC and precision recall curves
7. Shows the missed patients and the Grad-CAM maps
8. Tests whether the border of the image alone gives away the class
9. Saves the model and opens a Gradio demo

## Settings

| Setting | Value |
|---|---|
| Image size | 160 × 160 |
| Batch size | 32 |
| Augmentation (train only) | rotation 10°, shift 0.1, zoom 0.15 |
| Loss | binary crossentropy with class weights |
| Optimizer | Adam, 0.001 for the new layers, 0.00001 for fine-tuning |
| Epochs | up to 15, then up to 10 for fine-tuning |
| Random seed | 42 |

## How to run

In Google Colab, open `TB_detection.ipynb`, choose a GPU runtime and run all cells.

On your own computer, with Python 3.11:

```bash
git clone https://github.com/Abdoulaye279/tuberculosis-detection.git
cd tuberculosis-detection
pip install -r requirements.txt
jupyter notebook TB_detection.ipynb
```

The notebook writes `tb_model.keras` and `tb_threshold.json`. The model file is not stored in this repository.

## Limits

* Most normal images come from the RSNA collection, while the tuberculosis images come from the NLM and Belarus collections. A model can score well by recognising the source instead of the disease (see Results).
* There is no test on images from another hospital.
* The Grad-CAM maps are coded but their output is not saved in the notebook yet.
* The dataset gives no patient number, so two images of one patient may fall in train and test.
* Other lung diseases, such as pneumonia, are not covered.
* The score shown in the demo is not a probability of being ill.

## Files

```text
tuberculosis-detection/
├── .gitignore
├── README.md
├── TB_detection.ipynb
└── requirements.txt
```

## References

1. T. Rahman et al. [Reliable Tuberculosis Detection using Chest X-ray with Deep Learning, Segmentation and Visualization](https://arxiv.org/abs/2007.14895), 2020. Source of the dataset.
2. W. Ali et al. [Methods and applications of artificial intelligence in tuberculosis diagnostics](https://doi.org/10.1186/s10020-026-01580-8), Molecular Medicine, 2026.
3. S. Memon et al. [Integration of AI and ML in Tuberculosis Management](https://doi.org/10.3390/diseases13060184), Diseases, 2025.
4. World Health Organization. [Target product profile for a community based triage test](https://www.who.int/tools/target-product-profile-database/item/defining-the-needs-for-next-generation-assays-for-tuberculosis-tuberculosis-diagnostic-find-5074).

The full list is at the end of the notebook.

## Author

Abdoulaye KOITA
