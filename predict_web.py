"""Photo recognition page. Run:  python predict_web.py
Needs only NumPy and OpenCV (no TensorFlow). Does not change the rest of the project."""

import base64
import html
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).resolve().parent / "models" / "cnn_weights.npz"
NAMES = ["airplane","automobile","bird","cat","deer","dog","frog",
         "horse","ship","truck","man","woman","child"]
PORT = 8000
MAX_BYTES = 10_000_000


def conv(x, k, b):
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    return np.maximum(np.einsum("hwcij,ijco->hwo", win, k, optimize=True) + b, 0)


def pool(x):
    h, w, c = x.shape
    return x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def predict(rgb32, p):
    x = rgb32.astype(np.float32) / 255.0
    for i in (0, 2, 4):
        x = pool(conv(x, p[i], p[i + 1]))
    x = np.maximum(x.reshape(-1) @ p[6] + p[7], 0)
    z = x @ p[8] + p[9]
    e = np.exp(z - z.max())
    return e / e.sum()


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Object recognition</title>
<style>
:root{color-scheme:light dark;--bg:#eef3f8;--fg:#102542;--line:#9db4cf;--accent:#1565a8}
@media (prefers-color-scheme:dark){:root{--bg:#0a1a33;--fg:#e6edf7;--line:#35568c;--accent:#4da3e0}}
body{margin:0;background:var(--bg);color:var(--fg);font:1.05rem/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:34rem;margin:auto;padding:2rem 1rem}
input{display:block;box-sizing:border-box;width:100%;padding:1.5rem;border:2px dashed var(--line);border-radius:8px;font:inherit;color:inherit}
button{margin-top:1rem;padding:.7rem 1.4rem;border:0;border-radius:6px;background:var(--accent);color:#fff;font:inherit;cursor:pointer}
img{max-width:100%;max-height:20rem;margin-top:1.5rem}
meter{width:100%;height:1.2rem}
</style></head><body><main>
<h1>What is in your photo?</h1>
<p>This model knows 13 things: ten objects and people.</p>
<input type="file" id="file" accept="image/jpeg,image/png">
<button id="go">Recognize photo</button>
<div id="out" aria-live="polite"></div>
</main><script>
const out = document.getElementById('out');
document.getElementById('go').onclick = async () => {
  const f = document.getElementById('file').files[0];
  if (!f) { out.textContent = 'Choose a photo first.'; return; }
  out.textContent = 'Recognizing…';
  try {
    const r = await fetch('/predict', {method: 'POST', body: f});
    out.innerHTML = await r.text();
  } catch (e) { out.textContent = 'The program stopped. Run python predict_web.py again.'; }
};
</script></body></html>"""


def result_html(data, params):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        return "<p>That file is not a readable photo. Use JPG or PNG.</p>"
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    probs = predict(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), params)
    preview = base64.b64encode(cv2.imencode(".png", img)[1]).decode()
    rows = "".join(
        f"<p>{html.escape(NAMES[i])}: {probs[i]:.1%}<br><meter value='{probs[i]:.4f}'></meter></p>"
        for i in np.argsort(probs)[::-1]
    )
    return (
        f"<img alt='Your photo' src='data:image/png;base64,{preview}'>"
        f"<h2>This looks like: {NAMES[int(probs.argmax())]}</h2>{rows}"
    )


def make_handler(params):
    class Handler(BaseHTTPRequestHandler):
        def send(self, text, status=200):
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send(PAGE)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if size > MAX_BYTES:
                self.close_connection = True
                self.send("<p>The photo is over 10 MB. Use a smaller one.</p>", 413)
                return
            self.send(result_html(self.rfile.read(size), params))

    return Handler


def main():
    if not WEIGHTS.exists():
        raise SystemExit(f"Missing {WEIGHTS}\nDownload cnn_weights.npz from Colab into the models folder.")
    with np.load(WEIGHTS) as f:
        params = [f[f"arr_{i}"] for i in range(10)]
    server = HTTPServer(("127.0.0.1", PORT), make_handler(params))
    print(f"Open http://localhost:{PORT}  (press Ctrl+C to stop)")
    webbrowser.open(f"http://localhost:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
