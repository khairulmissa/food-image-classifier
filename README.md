# 🍕 Food Image Classifier: Fine-tuning MobileNetV2 on Food-101

An end-to-end computer vision project: classify food photos into **10 classes** by fine-tuning an ImageNet-pretrained **MobileNetV2** in PyTorch, comparing two transfer-learning strategies, and serving the final model through a **FastAPI** `/predict` endpoint.

**Final result:** **91.5% test accuracy** (macro F1 0.915) on 1,500 held-out images.

---

## Results

Both settings used the same data, augmentation, 5 epochs, batch size 64 and seed 42. Only the trainable layers changed. The final model was selected by **validation** accuracy; the test set was used only for reporting.

| Setting | What is trained | Trainable params | Val acc | Test acc | Test macro F1 | Train time (CPU) |
|---|---|---:|---:|---:|---:|---:|
| A: Feature extraction | Classifier head only (backbone frozen) | 12,810 | 85.8% | 86.9% | 0.869 | 43.1 min |
| **B: Partial fine-tuning** | Last backbone blocks (`features[14:]`) + head | 1,694,154 | **90.3%** | **91.5%** | **0.915** | 36.5 min |

Partial fine-tuning improved test accuracy by **4.7 percentage points**. Letting the last backbone blocks adapt to food images produced more task-specific features than the frozen ImageNet features alone.

### Per-class results (final model B, test set, 150 images per class)

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| chocolate_cake | 0.905 | 0.893 | 0.899 |
| donuts | 0.918 | 0.893 | 0.905 |
| french_fries | 0.973 | 0.960 | 0.966 |
| fried_rice | 0.937 | 0.893 | 0.915 |
| hamburger | 0.911 | 0.960 | 0.935 |
| ice_cream | 0.831 | 0.887 | 0.858 |
| pizza | 0.953 | 0.947 | 0.950 |
| ramen | 0.930 | 0.980 | 0.955 |
| steak | 0.910 | 0.880 | 0.895 |
| sushi | 0.890 | 0.860 | 0.875 |

### Confusion matrix

![Confusion matrix](images/confusion_matrix.png)

### Learning curves

![Learning curves](images/learning_curves.png)

Setting B reached 96.0% train accuracy against 90.3% validation accuracy by epoch 5, and its validation loss rose slightly in the last epoch (0.337 → 0.340). This is an early sign of overfitting, which is why the best-validation checkpoint is kept rather than the last epoch. Setting A showed no train/validation gap but plateaued lower.

---

## Error analysis

127 of 1,500 test images were misclassified.

![Sample misclassified test images](images/wrong_predictions.png)

- **`ice_cream` acts as a "magnet" class.** The three most frequent confusions are all *predicted* as ice cream: sushi → ice_cream (8), donuts → ice_cream (8) and chocolate_cake → ice_cream (6). This gives ice_cream the lowest precision (0.831). One likely reason is that ice cream photos vary a lot (cones, cups, sundaes, colourful toppings, display counters), so the class overlaps with other colourful desserts.
- **The food is not the main subject.** Examples include a person cooking (fried_rice) and bakery display cases (donuts).
- **Visually ambiguous images.** Raw fries in a pot of oil were predicted as ramen, and a cake served in a glass with whipped cream was predicted as ice cream. Food-101 is also known to contain some label noise.
- **Some errors are high-confidence** (above 0.9). A production version should add a confidence threshold, for example asking the user for another photo below 0.5.

---

## Method

### Data
- **Dataset:** [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., ECCV 2014). I used a Kaggle copy ([hari31416/food-101](https://www.kaggle.com/datasets/hari31416/food-101)).
- **Classes (10):** chocolate_cake, donuts, french_fries, fried_rice, hamburger, ice_cream, pizza, ramen, steak, sushi.
- **Split:** this Kaggle copy does not use the official 750/250 split; it has 950 "train" and 50 "validation" images per class. Fifty test images per class is too small for a reliable estimate, so I pooled all 1,000 images per class and made my own **stratified 70/15/15 split** (seed 42):
  - train **7,000**, validation **1,500**, test **1,500** (150 per class)
  - Because of this, results are **not directly comparable** to the official Food-101 benchmark.

### Preprocessing and augmentation
- **Train:** `RandomResizedCrop(224, scale=0.7–1.0)`, `RandomHorizontalFlip`, `ColorJitter(0.2, 0.2, 0.2)`, then ImageNet normalization.
- **Validation and test:** `Resize(256)` → `CenterCrop(224)`, then ImageNet normalization (deterministic).

### Model and training
- **Model:** torchvision MobileNetV2 with ImageNet weights. The 1000-class head was replaced with `Linear(1280 → 10)`.
- **Loss:** cross-entropy. **Optimizer:** Adam. **Scheduler:** cosine annealing. **Epochs:** 5. **Batch size:** 64.
- **Setting A:** backbone frozen; head only, lr 1e-3.
- **Setting B:** unfreeze `features[14:]` with lr 1e-4 (small steps to avoid destroying pretrained features) and the head with lr 1e-3 (differential learning rates).
- The best checkpoint by validation accuracy is restored after training.

### Engineering notes
- **No GPU or internet in the Kaggle session.** Training ran on CPU, which is why I fine-tuned only the last backbone blocks rather than the whole network.
- **Pretrained weights from a third-party Kaggle dataset** ([hanineaymen/mobilenet-pytorch](https://www.kaggle.com/datasets/hanineaymen/mobilenet-pytorch)). Before using them I verified that the file's **SHA-256 hash matches the official torchvision file** (`mobilenet_v2-b0353104.pth`), and loaded it with `weights_only=True`.
- **Deployment numbers (final model):** 9.2 MB weights file, about **23.8 ms per image** on CPU (batch size 1).

---

## Demo API (FastAPI)

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000/docs> and try `POST /predict` with a food image. Example response:

```json
{
  "prediction": "pizza",
  "top_k": [
    {"class": "pizza", "confidence": 0.97},
    {"class": "chocolate_cake", "confidence": 0.01},
    {"class": "sushi", "confidence": 0.01}
  ]
}
```

*(Values above show the response format only.)*

---

## Repository structure

```
├── food_classifier.ipynb   # full pipeline: data → training → evaluation (Kaggle notebook)
├── app.py                  # FastAPI inference server (/predict)
├── requirements.txt
├── model_best.pth          # final model weights (Setting B)
├── class_names.json        # class index → name
├── results.json            # all reported metrics
└── images/                 # figures used in this README
```

## Reproduce

1. Create a Kaggle notebook and attach two datasets as inputs: `hari31416/food-101` and `hanineaymen/mobilenet-pytorch`.
2. Upload `food_classifier.ipynb` and run all cells. CPU is enough; a GPU will be much faster.
3. Results will vary slightly with hardware and library versions. The numbers in this README come from a single run with seed 42.

## Limitations and next steps

- Results come from a single run on a 10-class subset with a custom split.
- Only 5 epochs, with partial (not full) fine-tuning, because training ran on CPU.
- **Next steps:** full fine-tuning on a GPU, all 101 classes, stronger augmentation, comparing other backbones (ResNet-50, EfficientNet), adding a confidence threshold in the API, and exporting to ONNX/TFLite for on-device use in a mobile app.

## Acknowledgements

- L. Bossard, M. Guillaumin, L. Van Gool. *Food-101: Mining Discriminative Components with Random Forests.* ECCV 2014.
- PyTorch and torchvision.

---

**Author:** Muhammad Khairulmissa Miswany, Software Engineering student at Universiti Kuala Lumpur (MIIT).
