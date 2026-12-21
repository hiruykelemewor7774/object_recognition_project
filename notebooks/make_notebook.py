import pathlib
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t))
code = lambda t: C.append(nbf.v4.new_code_cell(t))

md("""# Lab 9 – Edge Detection and Object Recognition (CIFAR-10: airplane, automobile, bird)

This notebook walks through the whole experiment step by step using the modules in `src/`.
It is the **interactive version** of `python main.py`: same functions, same random seed (42), same data subset.

**Pipeline:** load data → inspect → preprocess → edge detection (Canny / Sobel / Laplacian) → HOG features → SVM and KNN → CNN → evaluation.

> Run the cells from top to bottom. Figures made here are saved in `outputs/notebook_run/` so they do not overwrite the results of `main.py`.""")

code("""import os, sys, pathlib, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

# make `import src...` work whether the notebook is started from notebooks/ or from the project root
ROOT = pathlib.Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

from src import config
from src.dataset_loader import load_cifar10_subset, inspect_dataset
from src.preprocessing import preprocess_batch, prepare_cnn_inputs
from src.edge_detection import canny_batch, edge_density
from src.feature_extraction import extract_hog_batch
from src.svm_model import train_svm
from src.knn_model import train_knn
from src.evaluation import (compute_metrics, save_classification_report, plot_confusion_matrix,
                            plot_training_history, plot_model_comparison, plot_sample_predictions)
from src import visualization as viz

OUT = ROOT / "outputs" / "notebook_run"
OUT.mkdir(parents=True, exist_ok=True)
print("Project folder:", ROOT)""")

md("""## 1. Load and inspect the dataset
We use **three CIFAR-10 classes** (airplane, automobile, bird) with 1,500 training and 500 test images per class.
Every image is a 32×32 RGB picture stored as numbers 0–255.""")
code("""x_train, y_train, x_test, y_test = load_cifar10_subset()   # source='auto': folder if present, otherwise Keras download
info = inspect_dataset(x_train, y_train, x_test, y_test)
viz.plot_dataset_samples(x_train, y_train, OUT / "01_dataset_samples.png", show=True)""")

md("""## 2. Preprocessing
1. **Resize** 32×32 → 64×64 (bicubic) so gradients can be computed over more pixels.
2. **Grayscale**: $Y = 0.299R + 0.587G + 0.114B$ (edges depend on brightness change, not colour).
3. **Gaussian blur** (5×5, σ=1) to suppress noise before differentiating.
4. **Normalisation**: the CNN receives pixels scaled to [0, 1]; the SVM/KNN receive standardised HOG features (inside their pipelines).""")
code("""train_pp = preprocess_batch(x_train)
test_pp = preprocess_batch(x_test)
print({k: v.shape for k, v in train_pp.items()})
viz.plot_preprocessing_pipeline(x_train, y_train, OUT / "02_preprocessing_pipeline.png", show=True)
viz.plot_rgb_vs_gray(x_train, y_train, OUT / "03_rgb_vs_grayscale.png", show=True)
viz.plot_blur_comparison(x_train, y_train, OUT / "04_gaussian_blur_comparison.png", show=True)""")

md("""## 3. Edge detection (the heart of Lab 9)
* **Sobel** – first derivative: $G=\\sqrt{G_x^2+G_y^2}$ using 3×3 kernels; gives thick, graded edge strength.
* **Laplacian** – second derivative: $\\nabla^2 f = \\partial^2 f/\\partial x^2 + \\partial^2 f/\\partial y^2$; sharp but very noise-sensitive.
* **Canny** – blur → gradient → non-maximum suppression → double threshold → hysteresis; thin, clean, binary edges.

Each figure shows the six stages for one image: original, grayscale, Gaussian blur, Canny, Sobel, Laplacian.""")
code("""for class_id, i in enumerate(viz.first_index_per_class(y_train)):
    name = config.CLASS_NAMES[class_id]
    viz.plot_edge_comparison(x_train[i], f"Edge detection comparison - {name}", OUT / f"05_edge_{name}.png", show=True)""")
code("""# How "edgy" is each class?  (fraction of pixels marked as Canny edge)
canny_train = canny_batch(train_pp["blurred"])
dens = np.array([edge_density(e) for e in canny_train])
pd.DataFrame({"class": config.CLASS_NAMES,
              "mean_canny_edge_density": [dens[y_train == c].mean() for c in range(3)],
              "std": [dens[y_train == c].std() for c in range(3)]}).round(4)""")

md("""## 4. Feature extraction with HOG
HOG divides the image into 8×8-pixel cells, builds a histogram of gradient directions (9 bins) in every cell and normalises them over 2×2-cell blocks. For a 64×64 image this gives **1,764 numbers per image**.""")
code("""hog_train = extract_hog_batch(train_pp["blurred"])
hog_test = extract_hog_batch(test_pp["blurred"])
print("HOG matrices:", hog_train.shape, hog_test.shape)
viz.plot_hog_visualization(x_train, y_train, OUT / "07_hog_visualization.png", show=True)""")

md("""## 5. Traditional machine learning: SVM and KNN
Both models use standardised HOG features. The hyper-parameter (C for SVM, k for KNN) is chosen by 3-fold cross-validation on the **training** set only; the test set is used once, for the final evaluation.""")
code("""svm, svm_params, svm_cv = train_svm(hog_train, y_train)
print("SVM best params:", svm_params, "| CV accuracy: %.4f" % svm_cv)
y_pred_svm = svm.predict(hog_test)
print(save_classification_report(y_test, y_pred_svm, OUT / "report_svm.txt"))
plot_confusion_matrix(y_test, y_pred_svm, "Confusion matrix - SVM (HOG)", OUT / "cm_svm.png", show=True);""")
code("""knn, knn_params, knn_cv = train_knn(hog_train, y_train)
print("KNN best params:", knn_params, "| CV accuracy: %.4f" % knn_cv)
y_pred_knn = knn.predict(hog_test)
print(save_classification_report(y_test, y_pred_knn, OUT / "report_knn.txt"))
plot_confusion_matrix(y_test, y_pred_knn, "Confusion matrix - KNN (HOG)", OUT / "cm_knn.png", show=True);""")

md("""## 6. Deep learning: a basic CNN (TensorFlow / Keras)
Input 32×32×3 → three blocks of *Conv2D + ReLU + MaxPooling* (32, 64, 128 filters) → Flatten → Dense(128, ReLU) → Dropout(0.5) → Dense(3, softmax).
15 % of the training data is held out as a **validation set**; training stops early when validation loss stops improving.""")
code("""from src.cnn_model import build_cnn, train_cnn, predict_classes, draw_cnn_architecture
cnn_preview = build_cnn()
cnn_preview.summary()""")
code("""cnn, history, split = train_cnn(prepare_cnn_inputs(x_train), y_train)
print(split, "| epochs run:", len(history["loss"]))
draw_cnn_architecture(cnn, OUT / "cnn_architecture.png", show=True)
plot_training_history(history, OUT, show=True)""")
code("""y_pred_cnn = predict_classes(cnn, prepare_cnn_inputs(x_test))
print(save_classification_report(y_test, y_pred_cnn, OUT / "report_cnn.txt"))
plot_confusion_matrix(y_test, y_pred_cnn, "Confusion matrix - CNN (RGB)", OUT / "cm_cnn.png", show=True);""")

md("## 7. Comparison of the three models")
code("""results = {"SVM (HOG)": compute_metrics(y_test, y_pred_svm),
           "KNN (HOG)": compute_metrics(y_test, y_pred_knn),
           "CNN (RGB)": compute_metrics(y_test, y_pred_cnn)}
results_df = pd.DataFrame(results).T.round(4)
display(results_df)
plot_model_comparison(results_df, OUT / "model_comparison.png", show=True)""")
code("""plot_sample_predictions(x_test, y_test, y_pred_cnn, "Sample predictions - CNN (green = correct, red = wrong)",
                        OUT / "sample_predictions_cnn.png", show=True)""")

md("""## 8. Notes
* The numbers in this notebook come from the run you see above. They should match `outputs/results/model_comparison.csv` produced by `python main.py` (same seed), up to tiny numerical differences on different computers.
* A 1,500-image test set gives roughly ±1.8 percentage points of statistical uncertainty on an accuracy near 85 %, so very small differences between models should not be over-interpreted.
* See `report/final_report.md` for the full discussion.""")

nb.cells = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, str(pathlib.Path(__file__).resolve().parent / "object_recognition.ipynb"))
print("notebook written with", len(C), "cells")