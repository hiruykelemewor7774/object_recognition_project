"""Create a clickable results dashboard (one self-contained HTML file).

Run AFTER `python main.py`:

    python dashboard/make_dashboard.py

Then double-click dashboard/results_dashboard.html (opens in any browser, works offline).
Each card is clickable and shows its own content; the badge on the card is the number of
content items inside it.
"""
import base64
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
IMG, GRAPH, CM, RES = OUT / "images", OUT / "graphs", OUT / "confusion_matrices", OUT / "results"


# ------------------------------------------------------------------ small builders
def image_item(title, path):
    path = Path(path)
    if not path.exists():
        return None
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"title": title, "html": f'<img alt="{html.escape(title)}" src="data:image/png;base64,{data}">'}


def text_item(title, path):
    path = Path(path)
    if not path.exists():
        return None
    return {"title": title, "html": f"<pre>{html.escape(path.read_text(encoding='utf-8'))}</pre>"}


def table_item(title, df, index=True, fmt="{:.4f}"):
    if df is None:
        return None
    cells = lambda v: fmt.format(v) if isinstance(v, float) else html.escape(str(v))
    head = ("<th></th>" if index else "") + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = ""
    for idx, row in df.iterrows():
        rows += "<tr>" + (f"<th>{html.escape(str(idx))}</th>" if index else "") + \
                "".join(f"<td>{cells(v)}</td>" for v in row) + "</tr>"
    return {"title": title, "html": f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"}


def read_csv(path, **kw):
    return pd.read_csv(path, **kw) if Path(path).exists() else None


def clean(items):
    return [i for i in items if i]


# ------------------------------------------------------------------ data
comparison = read_csv(RES / "model_comparison.csv", index_col=0)
ablation = read_csv(RES / "ablation_results.csv", index_col=0)
edge_stats = read_csv(RES / "edge_statistics.csv")


def model_card(tag, name, extra=()):
    metrics = None
    summary = "run main.py first"
    if comparison is not None and name in comparison.index:
        metrics = comparison.loc[[name]]
        summary = f"Accuracy {metrics['accuracy'].iloc[0] * 100:.2f}%"
    items = clean([
        table_item("Test-set metrics (macro-averaged)", metrics),
        text_item("Classification report (per class)", RES / f"classification_report_{tag}.txt"),
        image_item("Confusion matrix", CM / f"confusion_matrix_{tag}.png"),
        table_item("Confusion matrix numbers (rows = true, columns = predicted)",
                   read_csv(CM / f"confusion_matrix_{tag}.csv", index_col=0), fmt="{:.0f}"),
        image_item("Sample predictions (green = correct, red = wrong)", IMG / f"sample_predictions_{tag}.png"),
        *extra,
    ])
    return {"id": tag, "title": name, "subtitle": summary, "items": items}


cnn_extra = [
    image_item("CNN architecture", GRAPH / "cnn_architecture.png"),
    image_item("Training vs validation accuracy", GRAPH / "cnn_accuracy_curve.png"),
    image_item("Training vs validation loss", GRAPH / "cnn_loss_curve.png"),
    text_item("Keras model summary", RES / "cnn_summary.txt"),
]

cards = [
    {"id": "compare", "title": "Model comparison",
     "subtitle": "SVM vs KNN vs CNN" if comparison is not None else "run main.py first",
     "items": clean([table_item("All models on the test set", comparison),
                     image_item("Comparison chart", GRAPH / "model_comparison.png")])},
    {"id": "edges", "title": "Edge detection (Lab 9)", "subtitle": "Canny, Sobel, Laplacian",
     "items": clean([
         image_item("Edge detection: one image of each class", IMG / "06_edge_detection_all_classes.png"),
         image_item("Airplane: six-panel comparison", IMG / "05_edge_detection_airplane.png"),
         image_item("Automobile: six-panel comparison", IMG / "05_edge_detection_automobile.png"),
         image_item("Bird: six-panel comparison", IMG / "05_edge_detection_bird.png"),
         image_item("Preprocessing pipeline", IMG / "02_preprocessing_pipeline.png"),
         image_item("Gaussian blur before / after", IMG / "04_gaussian_blur_comparison.png"),
         image_item("HOG feature visualisation", IMG / "07_hog_visualization.png"),
         table_item("Mean Canny edge density per class", edge_stats, index=False, fmt="{:.4f}"),
     ])},
    model_card("svm", "SVM (HOG)"),
    model_card("knn", "KNN (HOG)"),
    model_card("cnn", "CNN (RGB)", cnn_extra),
    {"id": "ablation", "title": "Preprocessing ablation", "subtitle": "SVM on three feature sets",
     "items": clean([table_item("SVM accuracy per feature set", ablation),
                     image_item("Ablation chart", GRAPH / "feature_ablation.png")])},
]
for card in cards:
    card["count"] = len(card["items"])

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>Lab 9 results dashboard</title>
<script>
/* set the theme before the page is drawn (no flash): saved choice, otherwise the device setting */
(function(){var t=null;try{t=localStorage.getItem('theme')}catch(e){}
if(!t){t=window.matchMedia&&matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'}
document.documentElement.setAttribute('data-theme',t)})();
</script>
<style>
:root{--bg:#f4f6f9;--nav:#ffffff;--card:#ffffff;--text:#1d2733;--muted:#586878;--accent:#1f78b4;--accent-text:#ffffff;--line:#d3dce5;--soft:#eef2f6}
:root[data-theme=dark]{--bg:#0a1a33;--nav:#0d2347;--card:#11284f;--text:#e6edf7;--muted:#a3b6d1;--accent:#4da3e0;--accent-text:#06172e;--line:#27457e;--soft:#0e2244}
@media (prefers-color-scheme:dark){:root:not([data-theme]){--bg:#0a1a33;--nav:#0d2347;--card:#11284f;--text:#e6edf7;--muted:#a3b6d1;--accent:#4da3e0;--accent-text:#06172e;--line:#27457e;--soft:#0e2244}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{margin:0;font-family:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;background:var(--bg);color:var(--text);line-height:1.45;transition:background .2s,color .2s}
nav{position:sticky;top:0;z-index:10;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;
  background:var(--nav);border-bottom:1px solid var(--line);
  padding:10px max(clamp(12px,3vw,28px),env(safe-area-inset-right)) 10px max(clamp(12px,3vw,28px),env(safe-area-inset-left));padding-top:max(10px,env(safe-area-inset-top))}
nav .brand{font-weight:700;font-size:clamp(1rem,2.6vw,1.35rem);min-width:0;flex:1 1 220px}
nav .brand small{display:block;font-weight:400;color:var(--muted);font-size:.8rem}
#themeBtn{cursor:pointer;min-height:44px;min-width:44px;padding:8px 16px;border-radius:999px;border:1px solid var(--line);background:var(--soft);color:var(--text);
  font:inherit;font-weight:600;display:inline-flex;align-items:center;gap:8px;margin-left:auto}
#themeBtn:hover{border-color:var(--accent)}
#themeBtn:focus-visible,.card:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
#themeBtn .icon{font-size:1.15rem;line-height:1}
.intro{margin:0;padding:16px clamp(12px,3vw,28px) 0;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,220px),1fr));gap:clamp(10px,2vw,16px);padding:16px clamp(12px,3vw,28px)}
.card{all:unset;box-sizing:border-box;cursor:pointer;min-height:44px;background:var(--card);border:2px solid var(--line);border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:6px;transition:transform .12s,border-color .12s}
.card:hover{transform:translateY(-2px);border-color:var(--accent)}
.card[aria-pressed=true]{border-color:var(--accent);box-shadow:0 0 0 3px color-mix(in srgb,var(--accent) 30%,transparent)}
.card h2{margin:0;font-size:1.1rem}.card .sub{color:var(--muted);font-size:.95rem}
.badge{align-self:flex-start;margin-top:6px;background:var(--accent);color:var(--accent-text);border-radius:999px;padding:3px 12px;font-weight:700;font-size:.9rem}
#panel{margin:0 clamp(12px,3vw,28px) 40px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:clamp(12px,3vw,20px);scroll-margin-top:84px}
#panel h2{margin-top:0;font-size:clamp(1.1rem,3vw,1.4rem)}.hint{color:var(--muted)}
section.item{margin:20px 0;border-top:1px solid var(--line);padding-top:14px}
section.item h3{margin:0 0 10px;font-size:1rem;display:flex;align-items:center;gap:8px}
section.item h3 span{flex:none;background:var(--accent);color:var(--accent-text);border-radius:50%;width:26px;height:26px;display:inline-flex;align-items:center;justify-content:center;font-size:.85rem;font-weight:700}
img{max-width:100%;height:auto;border-radius:6px;background:#fff}
pre{background:var(--soft);padding:12px;border-radius:6px;overflow:auto;font-size:.88rem;max-width:100%}
.tablewrap{overflow-x:auto;max-width:100%}
table{border-collapse:collapse}th,td{border:1px solid var(--line);padding:6px 12px;text-align:right;white-space:nowrap}
th{background:var(--soft)}tbody th{text-align:left}
@media (max-width:480px){th,td{padding:4px 8px;font-size:.85rem}pre{font-size:.78rem}.card{padding:14px}#themeBtn .label{display:none}#themeBtn{padding:8px 12px}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body>
<nav aria-label="Main navigation">
  <div class="brand">Edge Detection &amp; Object Recognition<small>Lab 9 results dashboard</small></div>
  <button id="themeBtn" type="button" aria-pressed="false" aria-label="Switch to dark mode" title="Switch colour mode">
    <span class="icon" aria-hidden="true">&#9790;</span><span class="label">Dark mode</span>
  </button>
</nav>
<main>
<p class="intro">Click a card to see its content. The badge shows how many items are inside the card.</p>
<div class="grid" id="grid"></div>
<div id="panel" aria-live="polite"><p class="hint">Select a card above.</p></div>
</main>
<script>
const CARDS = __DATA__;
const grid = document.getElementById('grid'), panel = document.getElementById('panel');
const btn = document.getElementById('themeBtn');
const reduceMotion = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

function syncButton(){
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  btn.setAttribute('aria-pressed', String(dark));
  btn.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
  btn.querySelector('.icon').innerHTML = dark ? '&#9728;' : '&#9790;';
  btn.querySelector('.label').textContent = dark ? 'Light mode' : 'Dark mode';
}
btn.addEventListener('click', () => {
  const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try { localStorage.setItem('theme', next); } catch (e) {}
  syncButton();
});
syncButton();

function show(card, button){
  document.querySelectorAll('.card').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
  let out = '<h2>' + card.title + ' &ndash; ' + card.count + ' item' + (card.count === 1 ? '' : 's') + '</h2>';
  if (!card.count) out += '<p class="hint">No content found. Run <code>python main.py</code> first, then rebuild this dashboard.</p>';
  card.items.forEach((it, i) => {
    out += '<section class="item"><h3><span>' + (i + 1) + '</span>' + it.title + '</h3><div class="tablewrap">' + it.html + '</div></section>';
  });
  panel.innerHTML = out;
  panel.scrollIntoView({behavior: reduceMotion ? 'auto' : 'smooth', block: 'start'});
}
CARDS.forEach(card => {
  const b = document.createElement('button');
  b.className = 'card'; b.type = 'button'; b.setAttribute('aria-pressed', 'false');
  b.innerHTML = '<h2>' + card.title + '</h2><div class="sub">' + card.subtitle + '</div><div class="badge">' + card.count + ' item' + (card.count === 1 ? '' : 's') + '</div>';
  b.addEventListener('click', () => show(card, b));
  grid.appendChild(b);
});
</script></body></html>
"""

target = ROOT / "dashboard" / "results_dashboard.html"
target.write_text(PAGE.replace("__DATA__", json.dumps(cards).replace("</", "<\\/")), encoding="utf-8")
print("Saved", target)
for c in cards:
    print(f"  card '{c['title']}': {c['count']} items")