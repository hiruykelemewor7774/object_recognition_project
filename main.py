"""Run the complete project:  python main.py

Steps: load data -> inspect -> preprocess -> edge detection -> HOG features ->
feature ablation -> train SVM / KNN / CNN -> evaluate -> save figures, tables, models.

Useful options:
  --skip-cnn   run everything except the TensorFlow CNN
  --cnn-only   run only the CNN and merge it into results of an earlier run
"""
import os

# Save figures to files without opening windows (must be set before importing pyplot).
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide noisy TensorFlow messages

import argparse
import json
import logging
import random
import sys
import time

import numpy as np
import pandas as pd

from src import config
from src.dataset_loader import inspect_dataset, load_cifar10_subset
from src.edge_detection import canny_batch, edge_density
from src.evaluation import (compute_metrics, plot_ablation, plot_confusion_matrix,
                            plot_model_comparison, plot_sample_predictions,
                            plot_training_history, save_classification_report, save_results)
from src.feature_extraction import extract_canny_hog_batch, extract_hog_batch
from src.knn_model import save_model as save_knn, train_knn
from src.preprocessing import prepare_cnn_inputs, preprocess_batch
from src.svm_model import save_model as save_svm, train_svm, train_svm_fixed
from src.visualization import (first_index_per_class, plot_blur_comparison,
                               plot_dataset_samples, plot_edge_comparison, plot_edge_gallery,
                               plot_hog_visualization, plot_preprocessing_pipeline,
                               plot_rgb_vs_gray)

logger = logging.getLogger("main")


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 edge detection + object recognition")
    parser.add_argument("--train-per-class", type=int, default=config.TRAIN_PER_CLASS)
    parser.add_argument("--test-per-class", type=int, default=config.TEST_PER_CLASS)
    parser.add_argument("--epochs", type=int, default=config.CNN_EPOCHS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--source", choices=["auto", "keras", "folder"], default="auto",
                        help="where to read CIFAR-10 from (default: auto)")
    parser.add_argument("--skip-cnn", action="store_true", help="skip the TensorFlow CNN")
    parser.add_argument("--cnn-only", action="store_true",
                        help="run only the CNN and merge with results of an earlier run")
    parser.add_argument("--output-root", default=str(config.PROJECT_ROOT),
                        help="folder that will contain outputs/ and models/")
    return parser.parse_args()


def setup_logging(results_dir, append):
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(results_dir / "run_log.txt", mode="a" if append else "w",
                                    encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S", handlers=handlers)


def timed(label):
    """Returns a function that logs (and returns) seconds elapsed since creation."""
    start = time.time()

    def done():
        seconds = time.time() - start
        logger.info("  [%s finished in %.1f s]", label, seconds)
        return seconds
    return done


def evaluate_model(name, tag, y_test, y_pred, x_test_rgb, paths, results):
    """Metrics + classification report + confusion matrix + sample predictions."""
    metrics = compute_metrics(y_test, y_pred)
    results[name] = metrics
    report = save_classification_report(y_test, y_pred,
                                        paths["results"] / f"classification_report_{tag}.txt")
    plot_confusion_matrix(y_test, y_pred, f"Confusion matrix - {name}",
                          paths["confusion"] / f"confusion_matrix_{tag}.png")
    plot_sample_predictions(x_test_rgb, y_test, y_pred, f"Sample predictions - {name}",
                            paths["images"] / f"sample_predictions_{tag}.png")
    logger.info("%s -> accuracy %.4f | precision %.4f | recall %.4f | F1 %.4f", name,
                metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1_score"])
    logger.info("\n%s", report)


def run_classical(args, paths, data, run_info, results):
    """Preprocessing, edge detection, HOG, ablation, SVM and KNN."""
    x_train, y_train, x_test, y_test = data

    # ---- preprocessing (resize, grayscale, noise reduction)
    logger.info("=== 2. Preprocessing (resize, grayscale, Gaussian blur) ===")
    t = timed("preprocess")
    train_pp = preprocess_batch(x_train)
    test_pp = preprocess_batch(x_test)
    run_info["timing_seconds"]["preprocess"] = t()
    plot_preprocessing_pipeline(x_train, y_train, paths["images"] / "02_preprocessing_pipeline.png")
    plot_rgb_vs_gray(x_train, y_train, paths["images"] / "03_rgb_vs_grayscale.png")
    plot_blur_comparison(x_train, y_train, paths["images"] / "04_gaussian_blur_comparison.png")

    # ---- edge detection (Lab 9)
    logger.info("=== 3. Edge detection: Canny / Sobel / Laplacian ===")
    for class_id, i in enumerate(first_index_per_class(y_train)):
        name = config.CLASS_NAMES[class_id]
        plot_edge_comparison(x_train[i], f"Edge detection comparison - {name}",
                             paths["images"] / f"05_edge_detection_{name}.png")
    plot_edge_gallery(x_train, y_train, paths["images"] / "06_edge_detection_all_classes.png")

    canny_train = canny_batch(train_pp["blurred"])
    densities = np.array([edge_density(e) for e in canny_train])
    edge_stats = pd.DataFrame({
        "class": config.CLASS_NAMES,
        "mean_canny_edge_density": [densities[y_train == c].mean() for c in range(3)],
        "std_canny_edge_density": [densities[y_train == c].std() for c in range(3)],
    })
    edge_stats.to_csv(paths["results"] / "edge_statistics.csv", index=False, float_format="%.4f")
    logger.info("Canny edge density per class:\n%s", edge_stats.to_string(index=False))

    # ---- HOG features
    logger.info("=== 4. HOG feature extraction ===")
    t = timed("hog")
    hog_train_blur = extract_hog_batch(train_pp["blurred"])
    hog_test_blur = extract_hog_batch(test_pp["blurred"])
    run_info["timing_seconds"]["hog_blurred"] = t()
    logger.info("HOG feature matrix: train %s, test %s", hog_train_blur.shape, hog_test_blur.shape)
    plot_hog_visualization(x_train, y_train, paths["images"] / "07_hog_visualization.png")

    # ---- feature ablation (the main feature set was chosen BEFORE seeing these numbers)
    logger.info("=== 5. Ablation: which preprocessing helps the SVM? (fixed C=10) ===")
    t = timed("ablation")
    feature_sets = {
        "HOG on grayscale (no blur)": (extract_hog_batch(train_pp["gray"]),
                                       extract_hog_batch(test_pp["gray"])),
        "HOG on blurred grayscale (main)": (hog_train_blur, hog_test_blur),
        "HOG on Canny edge map": (extract_canny_hog_batch(train_pp["blurred"]),
                                  extract_canny_hog_batch(test_pp["blurred"])),
    }
    ablation = {}
    for label, (ftr, fte) in feature_sets.items():
        model = train_svm_fixed(ftr, y_train, c_value=10, seed=args.seed)
        ablation[label] = compute_metrics(y_test, model.predict(fte))
        logger.info("  %-34s accuracy %.4f", label, ablation[label]["accuracy"])
    ablation_df = save_results(ablation, paths["results"] / "ablation_results.json",
                               paths["results"] / "ablation_results.csv")
    plot_ablation(ablation_df, paths["graphs"] / "feature_ablation.png")
    run_info["timing_seconds"]["ablation"] = t()

    # ---- SVM
    logger.info("=== 6. Training SVM (RBF) on HOG features ===")
    t = timed("svm")
    svm, svm_params, svm_cv = train_svm(hog_train_blur, y_train, args.seed)
    run_info["timing_seconds"]["svm_train"] = t()
    logger.info("Best SVM params %s | CV accuracy %.4f", svm_params, svm_cv)
    save_svm(svm, paths["models"] / "svm_hog.joblib")
    evaluate_model("SVM (HOG)", "svm", y_test, svm.predict(hog_test_blur), x_test, paths, results)
    run_info["svm"] = {"best_params": svm_params, "cv_accuracy": svm_cv}

    # ---- KNN
    logger.info("=== 7. Training KNN on HOG features ===")
    t = timed("knn")
    knn, knn_params, knn_cv = train_knn(hog_train_blur, y_train)
    run_info["timing_seconds"]["knn_train"] = t()
    logger.info("Best KNN params %s | CV accuracy %.4f", knn_params, knn_cv)
    save_knn(knn, paths["models"] / "knn_hog.joblib")
    evaluate_model("KNN (HOG)", "knn", y_test, knn.predict(hog_test_blur), x_test, paths, results)
    run_info["knn"] = {"best_params": knn_params, "cv_accuracy": knn_cv}


def run_cnn(args, paths, data, run_info, results):
    """Train and evaluate the Keras CNN on the original 32x32 RGB images."""
    x_train, y_train, x_test, y_test = data
    logger.info("=== 8. Training CNN (TensorFlow/Keras) ===")
    try:
        from src.cnn_model import (draw_cnn_architecture, model_summary_text, predict_classes,
                                   save_history, train_cnn)
    except ImportError:
        logger.warning("TensorFlow is not installed - CNN skipped. Run: pip install tensorflow")
        return
    t = timed("cnn")
    cnn, history, split = train_cnn(prepare_cnn_inputs(x_train), y_train,
                                    epochs=args.epochs, seed=args.seed)
    run_info["timing_seconds"]["cnn_train"] = t()
    run_info["cnn"] = {"epochs_run": len(history["loss"]), **split}
    cnn.save(paths["models"] / "cnn_model.keras")
    save_history(history, paths["results"] / "cnn_history.json")
    (paths["results"] / "cnn_summary.txt").write_text(model_summary_text(cnn), encoding="utf-8")
    draw_cnn_architecture(cnn, paths["graphs"] / "cnn_architecture.png")
    plot_training_history(history, paths["graphs"])
    y_pred = predict_classes(cnn, prepare_cnn_inputs(x_test))
    evaluate_model("CNN (RGB)", "cnn", y_test, y_pred, x_test, paths, results)


def main():
    args = parse_args()
    paths = config.get_paths(args.output_root)
    setup_logging(paths["results"], append=args.cnn_only)
    random.seed(args.seed)
    np.random.seed(args.seed)

    run_info_path = paths["results"] / "run_info.json"
    results, run_info = {}, {"timing_seconds": {}}
    if args.cnn_only:   # keep the numbers of the earlier (classical) run
        if (paths["results"] / "metrics.json").exists():
            results = json.loads((paths["results"] / "metrics.json").read_text(encoding="utf-8"))
        if run_info_path.exists():
            run_info = json.loads(run_info_path.read_text(encoding="utf-8"))
    run_info["args_" + ("cnn_only" if args.cnn_only else "main")] = vars(args)

    # ---- 1. load + inspect
    logger.info("=== 1. Loading dataset ===")
    t = timed("load")
    data = load_cifar10_subset(args.train_per_class, args.test_per_class, args.seed, args.source)
    x_train, y_train, x_test, y_test = data
    run_info["dataset"] = inspect_dataset(*data)
    run_info["timing_seconds"]["load"] = t()
    if not args.cnn_only:
        plot_dataset_samples(x_train, y_train, paths["images"] / "01_dataset_samples.png")
        run_classical(args, paths, data, run_info, results)
    if not args.skip_cnn:
        run_cnn(args, paths, data, run_info, results)

    # ---- comparison + summary
    logger.info("=== 9. Saving comparison table and summary ===")
    results_df = save_results(results, paths["results"] / "metrics.json",
                              paths["results"] / "model_comparison.csv")
    plot_model_comparison(results_df, paths["graphs"] / "model_comparison.png")
    logger.info("\n%s", results_df.round(4).to_string())
    run_info_path.write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
    logger.info("Done. Figures are in outputs/, models in models/saved_models/.")


if __name__ == "__main__":
    main()