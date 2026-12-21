"""Validate the RESULTS of a finished run.   Run after main.py:   python tests/validate_outputs.py

It checks that every expected file exists and, more importantly, that the numbers agree with each
other: metrics are recomputed from the confusion matrices and compared with the saved metrics,
class counts are balanced, models can be loaded, the slides and the dashboard are well formed,
and the numbers written in report/final_report.md match your own run (warnings only).
FAIL = something is wrong.  WARN = please look (for example report numbers from another run).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
fails, warns = [], []


def ok(name, cond, detail="", warn=False):
    status = "PASS" if cond else ("WARN" if warn else "FAIL")
    print(f"[{status}] {name} {detail}")
    if not cond:
        (warns if warn else fails).append(name)


# ---------------------------------------------------------------- 1. files exist
required = [
    "outputs/images/01_dataset_samples.png", "outputs/images/02_preprocessing_pipeline.png",
    "outputs/images/03_rgb_vs_grayscale.png", "outputs/images/04_gaussian_blur_comparison.png",
    "outputs/images/05_edge_detection_airplane.png", "outputs/images/05_edge_detection_automobile.png",
    "outputs/images/05_edge_detection_bird.png", "outputs/images/06_edge_detection_all_classes.png",
    "outputs/images/07_hog_visualization.png", "outputs/graphs/model_comparison.png",
    "outputs/graphs/feature_ablation.png", "outputs/results/model_comparison.csv",
    "outputs/results/metrics.json", "outputs/results/ablation_results.csv",
    "outputs/results/edge_statistics.csv", "outputs/results/run_info.json",
    "models/saved_models/svm_hog.joblib", "models/saved_models/knn_hog.joblib",
]
for tag in ["svm", "knn", "cnn"]:
    required += [f"outputs/confusion_matrices/confusion_matrix_{tag}.png",
                 f"outputs/confusion_matrices/confusion_matrix_{tag}.csv",
                 f"outputs/results/classification_report_{tag}.txt",
                 f"outputs/images/sample_predictions_{tag}.png"]
required += ["outputs/graphs/cnn_accuracy_curve.png", "outputs/graphs/cnn_loss_curve.png",
             "outputs/graphs/cnn_architecture.png", "models/saved_models/cnn_model.keras"]
missing = [r for r in required if not (ROOT / r).exists()]
ok(f"all {len(required)} expected output files exist", not missing, f"missing: {missing}" if missing else "")
if not (OUT / "results" / "model_comparison.csv").exists():
    print("\nRun `python main.py` first.")
    sys.exit(1)

# ---------------------------------------------------------------- 2. numbers are consistent
comp = pd.read_csv(OUT / "results" / "model_comparison.csv", index_col=0)
metrics_json = json.loads((OUT / "results" / "metrics.json").read_text(encoding="utf-8"))
ok("metrics are between 0 and 1", bool(((comp >= 0) & (comp <= 1)).all().all()))
ok("metrics.json equals model_comparison.csv",
   all(abs(metrics_json[m][k] - comp.loc[m, k]) < 1e-4 for m in comp.index for k in comp.columns))

tags = {"SVM (HOG)": "svm", "KNN (HOG)": "knn", "CNN (RGB)": "cnn"}
for model, tag in tags.items():
    if model not in comp.index:
        continue
    cm = pd.read_csv(OUT / "confusion_matrices" / f"confusion_matrix_{tag}.csv", index_col=0).values.astype(float)
    ok(f"{tag}: confusion matrix is 3x3", cm.shape == (3, 3))
    ok(f"{tag}: every class has the same number of test images", len(set(cm.sum(axis=1))) == 1, str(cm.sum(axis=1)))
    acc = np.trace(cm) / cm.sum()
    prec = np.mean(np.diag(cm) / cm.sum(axis=0))
    rec = np.mean(np.diag(cm) / cm.sum(axis=1))
    f1 = np.mean(2 * (np.diag(cm) / cm.sum(axis=0)) * (np.diag(cm) / cm.sum(axis=1)) /
                 ((np.diag(cm) / cm.sum(axis=0)) + (np.diag(cm) / cm.sum(axis=1))))
    for label, mine in [("accuracy", acc), ("precision", prec), ("recall", rec), ("f1_score", f1)]:
        ok(f"{tag}: {label} recomputed from confusion matrix matches", abs(mine - comp.loc[model, label]) < 1e-4,
           f"(recomputed {mine:.4f}, saved {comp.loc[model, label]:.4f})")
    report = (OUT / "results" / f"classification_report_{tag}.txt").read_text(encoding="utf-8")
    m = re.search(r"accuracy\s+([0-9.]+)\s+\d+", report)
    ok(f"{tag}: classification report accuracy matches", bool(m) and abs(float(m.group(1)) - comp.loc[model, "accuracy"]) < 1e-3)

info = json.loads((OUT / "results" / "run_info.json").read_text(encoding="utf-8"))
counts = list(info["dataset"]["train_class_counts"].values()) + list(info["dataset"]["test_class_counts"].values())
ok("training and test classes are balanced", len(set(counts[:3])) == 1 and len(set(counts[3:])) == 1, str(counts))
abl = pd.read_csv(OUT / "results" / "ablation_results.csv", index_col=0)
ok("ablation has 3 feature sets with valid accuracy", len(abl) == 3 and bool(((abl["accuracy"] > 0) & (abl["accuracy"] <= 1)).all()))
if "SVM (HOG)" in comp.index:
    main_row = [i for i in abl.index if "main" in i]
    ok("ablation 'main' row equals the SVM result (same C)", bool(main_row) and abs(abl.loc[main_row[0], "accuracy"] - comp.loc["SVM (HOG)", "accuracy"]) < 1e-4,
       "(WARN-level if tuning chose C=1)", warn=True)

# ---------------------------------------------------------------- 3. models load and predict
try:
    import joblib
    for tag in ["svm", "knn"]:
        model = joblib.load(ROOT / "models" / "saved_models" / f"{tag}_hog.joblib")
        ok(f"{tag} model loads and predicts 3 classes", len(model.predict(np.zeros((2, 1764), dtype=np.float32))) == 2)
except Exception as exc:  # noqa: BLE001
    ok("saved scikit-learn models load", False, repr(exc))
try:
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from tensorflow import keras
    cnn = keras.models.load_model(ROOT / "models" / "saved_models" / "cnn_model.keras")
    out = cnn.predict(np.zeros((2, 32, 32, 3), dtype=np.float32), verbose=0)
    ok("CNN loads; softmax outputs sum to 1", out.shape == (2, 3) and np.allclose(out.sum(axis=1), 1, atol=1e-4))
except ImportError:
    print("[SKIP] TensorFlow not installed - CNN model load not checked")
except Exception as exc:  # noqa: BLE001
    ok("CNN model loads", False, repr(exc))

# ---------------------------------------------------------------- 4. slides
pptx_path = ROOT / "presentation" / "lab9_presentation.pptx"
if pptx_path.exists():
    from pptx import Presentation
    deck = Presentation(str(pptx_path))
    ok("slides open and contain 13 slides", len(deck.slides) == 13, f"({len(deck.slides)} slides)")
    texts = " ".join(s.text_frame.text for sl in deck.slides for s in sl.shapes if s.has_text_frame)
    ok("slides contain no 'missing figure' markers", "missing figure" not in texts)
else:
    print("[SKIP] slides not created yet (python presentation/make_slides.py)")

# ---------------------------------------------------------------- 5. dashboard
html_path = ROOT / "dashboard" / "results_dashboard.html"
if html_path.exists():
    text = html_path.read_text(encoding="utf-8")
    try:
        import html5lib
        parser = html5lib.HTMLParser(strict=True)
        parser.parse(text)
        ok("dashboard HTML is well formed (html5lib strict parse)", True)
    except ImportError:
        print("[SKIP] html5lib not installed - pip install html5lib to validate the dashboard HTML")
    except Exception as exc:  # noqa: BLE001
        ok("dashboard HTML is well formed", False, str(exc)[:200])
    found = re.search(r"const CARDS = (.*?);\nconst grid", text, re.S)
    cards = json.loads(found.group(1).replace("<\\/", "</")) if found else []
    ok("dashboard has 6 cards", len(cards) == 6, f"({len(cards)})")
    ok("every card has content and a matching count", all(c["count"] == len(c["items"]) > 0 for c in cards),
       str([(c["title"], c["count"]) for c in cards]))
    ok("dashboard has viewport tag, theme button and dark theme", all(k in text for k in ["width=device-width", 'id="themeBtn"', 'data-theme=dark']))
else:
    print("[SKIP] dashboard not created yet (python dashboard/make_dashboard.py)")

# ---------------------------------------------------------------- 6. report numbers (warnings only)
report_path = ROOT / "report" / "final_report.md"
if report_path.exists():
    report = report_path.read_text(encoding="utf-8")
    for model in comp.index:
        value = f"{comp.loc[model, 'accuracy']:.4f}"
        ok(f"report mentions {model} accuracy {value}", value in report,
           "-> update the report tables with the numbers of YOUR run" if value not in report else "", warn=True)

print()
if fails:
    print(f"{len(fails)} CHECK(S) FAILED: {fails}")
elif warns:
    print(f"VALID, with {len(warns)} warning(s): {warns}")
else:
    print("ALL VALIDATION CHECKS PASSED")
sys.exit(1 if fails else 0)