"""Quality-control script.  Run from the project folder:   python tests/check_project.py

It checks syntax, imports, data loading, preprocessing, edge detection, HOG features
and then runs the whole pipeline on a TINY dataset in a temporary folder, verifying that
all expected result files are created.  It never touches your real outputs/ folder.
"""
import os
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

failures = []


def check(name, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")
    if not condition:
        failures.append(name)


# 1. syntax of every Python file
for path in sorted(list(ROOT.glob("*.py")) + list((ROOT / "src").glob("*.py")) + list((ROOT / "tests").glob("*.py"))):
    try:
        py_compile.compile(str(path), doraise=True)
        check(f"syntax {path.relative_to(ROOT)}", True)
    except py_compile.PyCompileError as exc:
        check(f"syntax {path.relative_to(ROOT)}", False, str(exc))

# 2. imports
import importlib
for module in ["config", "dataset_loader", "preprocessing", "edge_detection",
               "feature_extraction", "svm_model", "knn_model", "evaluation", "visualization"]:
    try:
        importlib.import_module(f"src.{module}")
        check(f"import src.{module}", True)
    except Exception as exc:  # noqa: BLE001
        check(f"import src.{module}", False, repr(exc))
try:
    importlib.import_module("src.cnn_model")
    import tensorflow  # noqa: F401
    have_tf = True
    check("import src.cnn_model + tensorflow", True)
except Exception as exc:  # noqa: BLE001
    have_tf = False
    print(f"[SKIP] TensorFlow not available ({exc!r}) - CNN checks skipped")

# 3-6. data, preprocessing, edges, HOG on a few images
import numpy as np
from src import config
from src.dataset_loader import load_cifar10_subset
from src.edge_detection import apply_all_edge_detectors
from src.feature_extraction import extract_hog_batch
from src.preprocessing import preprocess_batch

x_tr, y_tr, x_te, y_te = load_cifar10_subset(10, 5, seed=1)
check("dataset shapes", x_tr.shape == (30, 32, 32, 3) and x_te.shape == (15, 32, 32, 3), str(x_tr.shape))
check("labels are 0,1,2", set(np.unique(y_tr)) == {0, 1, 2})
pp = preprocess_batch(x_tr)
check("preprocess shapes", pp["gray"].shape == (30, 64, 64) and pp["blurred"].shape == (30, 64, 64))
edges = apply_all_edge_detectors(x_tr[0])
check("six edge-detection images", len(edges) == 6)
check("edge maps are 64x64 uint8", all(edges[k].shape[:2] == (64, 64) and edges[k].dtype == np.uint8 for k in edges))
check("Canny output is binary", set(np.unique(edges["4. Canny"])) <= {0, 255})
hog_features = extract_hog_batch(pp["blurred"])
check("HOG shape (30, 1764)", hog_features.shape == (30, 1764), str(hog_features.shape))

# 7. full pipeline on a tiny dataset in a temp folder
with tempfile.TemporaryDirectory() as tmp:
    cmd = [sys.executable, str(ROOT / "main.py"), "--train-per-class", "40", "--test-per-class", "20",
           "--epochs", "1", "--output-root", tmp]
    if not have_tf:
        cmd.append("--skip-cnn")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    check("main.py exits with code 0", result.returncode == 0, result.stderr[-300:] if result.returncode else "")
    expected = ["outputs/images/01_dataset_samples.png", "outputs/images/05_edge_detection_bird.png",
                "outputs/images/06_edge_detection_all_classes.png", "outputs/images/07_hog_visualization.png",
                "outputs/confusion_matrices/confusion_matrix_svm.png", "outputs/confusion_matrices/confusion_matrix_knn.png",
                "outputs/graphs/model_comparison.png", "outputs/graphs/feature_ablation.png",
                "outputs/results/metrics.json", "outputs/results/model_comparison.csv",
                "outputs/results/classification_report_svm.txt", "models/saved_models/svm_hog.joblib",
                "models/saved_models/knn_hog.joblib"]
    if have_tf:
        expected += ["outputs/graphs/cnn_accuracy_curve.png", "outputs/graphs/cnn_loss_curve.png",
                     "outputs/graphs/cnn_architecture.png", "outputs/confusion_matrices/confusion_matrix_cnn.png",
                     "models/saved_models/cnn_model.keras"]
    for rel in expected:
        check(f"created {rel}", (Path(tmp) / rel).exists())

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: {failures}"))
sys.exit(1 if failures else 0)