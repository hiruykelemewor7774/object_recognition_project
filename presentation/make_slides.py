"""Create the PowerPoint presentation for the project.

Run AFTER `python main.py` (it uses your own figures and numbers from outputs/):

    python presentation/make_slides.py

Result: presentation/lab9_presentation.pptx   (edit the [placeholders] on slide 1)
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
ACCENT = RGBColor(0x2E, 0x86, 0xC1)
GREY = RGBColor(0x44, 0x44, 0x44)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xEA, 0xF2, 0xF8)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


# ------------------------------------------------------------------ helpers
def add_text(slide, left, top, width, height, lines, size=20, color=GREY, bold=False,
             align=PP_ALIGN.LEFT):
    """lines: list of strings. A string starting with '-' becomes an indented sub-bullet."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(lines):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        sub = line.startswith("-")
        text = line.lstrip("- ").strip()
        para.text = ("– " if sub else "• ") + text if len(lines) > 1 else text
        para.alignment = align
        para.space_after = Pt(8)
        para.level = 1 if sub else 0
        for run in para.runs:
            run.font.size = Pt(size - 3 if sub else size)
            run.font.bold = bold
            run.font.color.rgb = color
            run.font.name = "Calibri"
    return box


def new_slide(title):
    slide = prs.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    add_text(slide, 0.5, 0.2, 12.3, 0.8, [title], size=32, color=WHITE, bold=True)
    return slide


def add_picture_fit(slide, path, left, top, width, height):
    """Insert an image scaled to fit inside the box (keeps aspect ratio, centred)."""
    path = Path(path)
    if not path.exists():
        add_text(slide, left, top, width, 1, [f"[missing figure: {path.name} - run main.py first]"], size=14)
        return
    w, h = Image.open(path).size
    scale = min(width / w, height / h)
    pw, ph = w * scale, h * scale
    slide.shapes.add_picture(str(path), Inches(left + (width - pw) / 2),
                             Inches(top + (height - ph) / 2), Inches(pw), Inches(ph))


def add_table(slide, rows, left, top, width, height, size=16):
    table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                                   Inches(width), Inches(height)).table
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(size)
                    run.font.name = "Calibri"
                    run.font.bold = (r == 0)
                    run.font.color.rgb = WHITE if r == 0 else GREY
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if r == 0 else (LIGHT if r % 2 else WHITE)


def read_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs) if Path(path).exists() else None


# ------------------------------------------------------------------ load real results
results = read_csv(OUT / "results" / "model_comparison.csv", index_col=0)
ablation = read_csv(OUT / "results" / "ablation_results.csv", index_col=0)
edge_stats = read_csv(OUT / "results" / "edge_statistics.csv")

# ------------------------------------------------------------------ 1 title
slide = prs.slides.add_slide(BLANK)
bg = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
add_text(slide, 0.8, 1.4, 11.7, 2.2, ["Edge Detection and Object Recognition"], size=44, color=WHITE, bold=True)
add_text(slide, 0.8, 2.9, 11.7, 1.2, ["Traditional Machine Learning vs Deep Learning on CIFAR-10"], size=26, color=WHITE)
add_text(slide, 0.8, 3.9, 11.7, 1.0, ["Group 1 – Chapter 8: 8.2 ML & DL for Object Recognition – Lab 9: Edge Detection"],
         size=18, color=WHITE)
add_text(slide, 0.8, 5.0, 11.7, 1.8, ["[University Name] – [Department]", "[Course Name]  |  Instructor: [Instructor Name]",
                                       "Group [No.]: [Student names]  |  [Date]"], size=16, color=WHITE)
for p in slide.shapes[-1].text_frame.paragraphs:   # remove bullets on the info block
    p.text = p.text.lstrip("• ")
    for run in p.runs:
        run.font.color.rgb, run.font.size = WHITE, Pt(16)

# ------------------------------------------------------------------ 2 objectives
slide = new_slide("Objectives and dataset")
add_text(slide, 0.6, 1.4, 6.2, 5.5, [
    "Compare Canny, Sobel and Laplacian edge detection",
    "Extract HOG features; train SVM and KNN",
    "Train a basic CNN (TensorFlow / Keras)",
    "Evaluate: accuracy, precision, recall, F1, confusion matrix",
    "Everything reproducible (seed 42)",
], size=22)
add_text(slide, 7.2, 1.4, 5.6, 5.5, [
    "Dataset: CIFAR-10 (32×32 colour images)",
    "-3 classes: airplane, automobile, bird",
    "-1,500 training + 500 test images per class",
    "-Test images never used for training",
], size=22)

# ------------------------------------------------------------------ 3 theory
slide = new_slide("Traditional machine learning vs CNN")
add_table(slide, [
    ["Aspect", "HOG + SVM / KNN", "CNN"],
    ["Features", "Designed by a human", "Learned from data"],
    ["Input", "Feature vector (1,764 HOG values)", "Raw pixels (32×32×3)"],
    ["Pipeline", "Two separate stages", "One end-to-end model"],
    ["Data / hardware", "Works with small data, no GPU", "Needs more data; GPU helps"],
    ["Interpretability", "Features easy to visualise", "Learned filters harder to read"],
], 0.6, 1.5, 12.1, 3.6, size=18)
add_text(slide, 0.6, 5.5, 12.1, 1.2, ["Main difference: WHO designs the features – a human or the training algorithm."],
         size=22, color=NAVY, bold=True)

# ------------------------------------------------------------------ 4 edge detectors
slide = new_slide("Edge detection: Sobel, Laplacian, Canny")
add_table(slide, [
    ["", "Sobel", "Laplacian", "Canny"],
    ["Idea", "1st derivative (gradient)", "2nd derivative", "Blur + gradient + thinning + thresholds"],
    ["Output", "Graded edge strength", "Graded response", "Thin binary edges"],
    ["Noise sensitivity", "Medium", "High", "Low"],
    ["Edge thickness", "Thick", "Thin, double lines", "1 pixel"],
], 0.6, 1.5, 12.1, 3.2, size=17)
add_text(slide, 0.6, 5.0, 12.1, 1.8, [
    "Gradient: G = √(Gx² + Gy²)     Laplacian: ∇²I = ∂²I/∂x² + ∂²I/∂y²",
    "Edges outline object shape – a strong cue for recognition",
], size=20)

# ------------------------------------------------------------------ 5 pipeline
slide = new_slide("Methodology")
add_text(slide, 0.6, 1.4, 12.1, 5.6, [
    "Load 3-class subset → resize 32×32 → 64×64 → grayscale → Gaussian blur (5×5)",
    "Edge detection (Canny, Sobel, Laplacian) for the Lab 9 figures",
    "HOG features (9 orientations, 8×8 cells, 2×2 blocks) → 1,764 numbers per image",
    "SVM (RBF) and KNN: hyper-parameters tuned by 3-fold cross-validation on training data only",
    "CNN: Conv-ReLU-MaxPool ×3 → Flatten → Dense → Dropout → Softmax; early stopping on a validation set",
    "Test set used once, for the final scores",
], size=22)

# ------------------------------------------------------------------ 6 edge results
slide = new_slide("Edge detection results")
add_picture_fit(slide, OUT / "images" / "06_edge_detection_all_classes.png", 0.4, 1.25, 12.5, 4.5)
add_text(slide, 0.6, 5.85, 12.1, 1.5, [
    "Canny: cleanest outlines   |   Sobel: graded strength   |   Laplacian: noisiest",
    "Edge detectors also respond to background texture, not only object boundaries",
], size=18)

# ------------------------------------------------------------------ 7 HOG
slide = new_slide("Feature extraction: HOG")
add_picture_fit(slide, OUT / "images" / "07_hog_visualization.png", 0.4, 1.3, 7.6, 5.7)
add_text(slide, 8.3, 1.6, 4.6, 5, [
    "Histogram of gradient directions per 8×8 cell",
    "Block normalisation reduces lighting effects",
    "Summarises where edges are and in which direction",
], size=20)

# ------------------------------------------------------------------ 8 CNN
slide = new_slide("CNN architecture")
add_picture_fit(slide, OUT / "graphs" / "cnn_architecture.png", 0.3, 1.4, 12.7, 2.3)
add_picture_fit(slide, OUT / "graphs" / "cnn_accuracy_curve.png", 0.5, 3.8, 6.0, 3.5)
add_picture_fit(slide, OUT / "graphs" / "cnn_loss_curve.png", 6.8, 3.8, 6.0, 3.5)

# ------------------------------------------------------------------ 9 results table
slide = new_slide("Results on the test set")
if results is not None:
    rows = [["Model", "Accuracy", "Precision", "Recall", "F1-score"]]
    for name, r in results.iterrows():
        rows.append([name, f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}", f"{r['f1_score']:.4f}"])
    add_table(slide, rows, 0.6, 1.5, 6.4, 0.6 + 0.55 * len(rows), size=16)
    best = results["accuracy"].idxmax()
    add_text(slide, 0.6, 4.6, 6.4, 2.4, [f"Highest accuracy: {best} ({results['accuracy'].max():.4f})",
                                          "Metrics are macro-averaged; with balanced classes recall = accuracy"], size=18)
else:
    add_text(slide, 0.6, 1.5, 6, 1, ["[Run main.py first]"], size=20)
add_picture_fit(slide, OUT / "graphs" / "model_comparison.png", 7.2, 1.4, 5.8, 5.5)

# ------------------------------------------------------------------ 10 confusion matrices
slide = new_slide("Confusion matrices")
spots = {"svm": (0.3, 1.3), "knn": (6.8, 1.3), "cnn": (0.3, 4.1)}   # (left, top) of each picture
for tag, (left, top) in spots.items():
    add_picture_fit(slide, OUT / "confusion_matrices" / f"confusion_matrix_{tag}.png", left, top, 6.2, 2.7)
lines = ["Rows = true class, columns = predicted class"]
for tag, label in [("svm", "SVM"), ("knn", "KNN"), ("cnn", "CNN")]:
    cm = read_csv(OUT / "confusion_matrices" / f"confusion_matrix_{tag}.csv", index_col=0)
    if cm is not None:
        off = cm.copy()
        for k in off.index:
            off.loc[k, k] = -1
        true_cls = off.max(axis=1).idxmax()
        pred_cls = off.loc[true_cls].idxmax()
        lines.append(f"{label}: most frequent error – true {true_cls} → predicted {pred_cls} ({int(cm.loc[true_cls, pred_cls])} images)")
add_text(slide, 6.9, 4.1, 6.1, 3.2, lines, size=16)

# ------------------------------------------------------------------ 11 ablation
slide = new_slide("Effect of preprocessing and edge information")
add_picture_fit(slide, OUT / "graphs" / "feature_ablation.png", 0.4, 1.4, 6.8, 4.5)
lines = ["Same SVM (C = 10) on three feature sets:"]
if ablation is not None:
    for name, r in ablation.iterrows():
        lines.append(f"-{name}: {r['accuracy']:.4f}")
if edge_stats is not None:
    lines.append("Mean Canny edge density per class:")
    for _, r in edge_stats.iterrows():
        lines.append(f"-{r['class']}: {r['mean_canny_edge_density']:.3f}")
add_text(slide, 7.5, 1.4, 5.4, 5.6, lines, size=18)

# ------------------------------------------------------------------ 12 discussion
slide = new_slide("Discussion and limitations")
add_text(slide, 0.6, 1.4, 12.1, 5.8, [
    "Compare the models using the table: small differences may be within the uncertainty of a 1,500-image test set (about ±1.8 points)",
    "Errors concentrate on similar-looking classes (see confusion matrices)",
    "CNN over-fits after a few epochs (validation loss rises) – early stopping and augmentation help",
    "Limitations: only 3 classes, small 32×32 images, one run and one seed, small hyper-parameter grids",
    "Improvements: all 10 classes, several seeds, data augmentation, transfer learning, colour features",
], size=21)

# ------------------------------------------------------------------ 13 conclusion
slide = new_slide("Conclusion")
concl = ["Canny gave the cleanest edges, Sobel the most informative graded strength, Laplacian the noisiest result"]
if results is not None:
    concl.append("Test accuracy – " + ", ".join(f"{n}: {r['accuracy']:.3f}" for n, r in results.iterrows()))
if ablation is not None and "HOG on Canny edge map" in ablation.index:
    concl.append(f"A classifier using only the binary Canny edge map still reached {ablation.loc['HOG on Canny edge map', 'accuracy']:.3f}"
                 " – edge structure carries much of the information")
concl.append("Everything is reproducible with: python main.py")
add_text(slide, 0.6, 1.5, 12.1, 5.5, concl, size=22)
add_text(slide, 0.6, 6.6, 12.1, 0.6, ["Thank you – questions?"], size=24, color=NAVY, bold=True)

target = ROOT / "presentation" / "lab9_presentation.pptx"
prs.save(str(target))
print("Saved", target, "with", len(prs.slides), "slides")