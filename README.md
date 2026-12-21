# Edge Detection and Object Recognition (Lab 9) – CIFAR-10: airplane, automobile, bird

University project: Group 1 – Chapter 8 – 8.2 Machine Learning & Deep Learning for Object Recognition – Lab 9: Edge Detection.

## 1. Objectives
* Compare Canny, Sobel and Laplacian edge detection on the same images.
* Extract HOG features and train SVM and KNN classifiers (traditional machine learning).
* Train a basic CNN (TensorFlow/Keras) and compare it with SVM and KNN.
* Evaluate with accuracy, precision, recall, F1-score, confusion matrices; save all figures and models.

## 2. Technologies
Python 3.10–3.12, NumPy, Pandas, OpenCV, Matplotlib, Seaborn, scikit-learn, scikit-image, TensorFlow/Keras, Jupyter.

## 3. Folder structure
```
object_recognition_project/
├── README.md, requirements.txt, main.py
├── data/README.md                 (optional offline dataset folder)
├── notebooks/make_notebook.py     (creates object_recognition.ipynb)
├── src/  config.py dataset_loader.py preprocessing.py edge_detection.py feature_extraction.py
│         svm_model.py knn_model.py cnn_model.py evaluation.py visualization.py
├── tests/check_project.py         (self-test of the code on a tiny dataset)
├── tests/validate_outputs.py      (validation of the results of a finished run)
├── presentation/make_slides.py    (creates lab9_presentation.pptx from your results)
├── dashboard/make_dashboard.py    (creates a clickable, responsive results_dashboard.html with dark mode)
├── outputs/ images/ graphs/ confusion_matrices/ results/    (created by main.py)
├── models/saved_models/                                      (created by main.py)
└── report/final_report.md
```

## 4. Installation (Windows + VS Code, step by step)
1. Install Python 3.12 (or 3.10/3.11) from python.org; tick **"Add python.exe to PATH"**.
2. Install VS Code and its "Python" extension. Create the folder structure above and paste each file.
3. In VS Code: *File → Open Folder…* → `object_recognition_project`. Open a terminal (*Terminal → New Terminal*, PowerShell).
4. Create and activate a virtual environment:
```
python -m venv venv
venv\Scripts\activate
```
(If PowerShell blocks it: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.)
5. Install the packages:
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Linux/macOS: use `python3 -m venv venv` and `source venv/bin/activate`.

## 5. Run
```
python tests/check_project.py          # optional: quick self-test on a tiny dataset (about 1 minute)
python main.py                         # the full experiment
python presentation/make_slides.py     # slides   -> presentation/lab9_presentation.pptx
python dashboard/make_dashboard.py     # dashboard -> dashboard/results_dashboard.html
python tests/validate_outputs.py       # validates everything above
```
Useful options for main.py: `--skip-cnn`, `--cnn-only`, `--epochs 10`, `--train-per-class 500 --test-per-class 200` (faster), `--source folder`.

**Dashboard:** double-click `dashboard/results_dashboard.html`. Click a card to see its content; the badge shows how many items it contains. The button at the top right switches between light mode and a navy dark mode (your choice is remembered). The page adapts to phones, tablets and computers.

**Validation:** `python tests/validate_outputs.py` recomputes accuracy, precision, recall and F1 from the confusion matrices, checks files, saved models, slides and the dashboard HTML, and warns if the numbers in `report/final_report.md` differ from your own run.

Notebook: `python notebooks/make_notebook.py`, then open `notebooks/object_recognition.ipynb` in VS Code and choose "Run All".

## 6. Expected outputs
* `outputs/images/` dataset samples, preprocessing, RGB vs grayscale, blur, six-panel edge figures (`05_*`, `06_*`), HOG, sample predictions.
* `outputs/graphs/` CNN accuracy/loss curves, CNN architecture, model comparison, feature ablation.
* `outputs/confusion_matrices/` PNG and CSV for SVM, KNN, CNN.
* `outputs/results/` `model_comparison.csv`, `metrics.json`, classification reports, `ablation_results.csv`, `edge_statistics.csv`, `run_log.txt`.
* `models/saved_models/` `svm_hog.joblib`, `knn_hog.joblib`, `cnn_model.keras`.

Reference run (1500 train / 500 test images per class, seed 42, JPEG copy of CIFAR-10): accuracy SVM 0.8467, KNN 0.7860, CNN 0.8693. Your numbers may differ slightly (different data copy, library versions, hardware). Always quote the numbers from **your own** `outputs/results/`, and update the report tables accordingly.

## 7. Troubleshooting
* *Keras download fails / no internet*: use the offline folder, see `data/README.md`.
* *`No module named tensorflow`*: run `pip install tensorflow` (needs Python 3.9–3.12, 64-bit); or run with `--skip-cnn`.
* *Slow run*: use smaller `--train-per-class` and `--epochs`.
* *`ModuleNotFoundError: src`*: run commands from inside the project folder.
* *Out of memory*: reduce `--train-per-class`.
* *Slides or dashboard show "missing figure" or "No content found"*: run `python main.py` first, then create them again.
* *`validate_outputs.py` prints WARN about the report*: the numbers in `final_report.md` come from the reference run; copy your own numbers from `outputs/results/model_comparison.csv` into the report tables.
* *`validate_outputs.py` says FAIL*: read the message after FAIL; it names the file or number that is inconsistent. Re-run `python main.py` and the steps after it.

## 8. Reproducing the experiment
Everything is seeded (`RANDOM_SEED = 42` in `src/config.py`). Same data, same command, same library versions give the same results.

## 9. Academic integrity
Understand every step before submitting, fill in the report placeholders, replace the numbers in the report with those of your own run, and follow your course's policy on the use of AI assistance.