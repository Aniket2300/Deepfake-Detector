
import io
import base64

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, request, render_template_string, jsonify

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["fake", "real"]
MODEL_PATH = "models/deepfake_resnet18.pt"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
denormalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)


def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 2)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        output = self.model(input_tensor)
        class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        return cam, class_idx, probs


print("Loading model...")
model = load_model()
gradcam = GradCAM(model, model.layer4[-1])
print("Model loaded. Starting server...")


def predict_and_visualize(pil_image):
    input_tensor = transform(pil_image).unsqueeze(0).to(device)
    input_tensor.requires_grad_()

    cam, class_idx, probs = gradcam.generate(input_tensor)

    img = denormalize(input_tensor[0].clone().detach()).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    heatmap = plt.get_cmap("inferno")(cam)[:, :, :3]
    overlay = (0.5 * img + 0.5 * heatmap).clip(0, 1)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(overlay)
    ax.axis("off")
    plt.tight_layout(pad=0)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    heatmap_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return CLASS_NAMES[class_idx], float(probs[class_idx]), heatmap_b64


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("photo")
    if not file or not file.filename:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        pil_image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Could not read that file as an image"}), 400

    label, prob, heatmap_b64 = predict_and_visualize(pil_image)
    return jsonify({
        "label": label,
        "confidence": round(prob * 100, 1),
        "heatmap": heatmap_b64,
    })


PAGE_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Deepfake Detector</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #0B0E14;
    --panel: #131720;
    --line: #232938;
    --text: #E7ECF3;
    --muted: #8891A3;
    --real: #37D6B4;
    --fake: #FF5D5D;
    --scan: #9FFFB0;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 40px 20px;
  }
  .wrap { width: 100%; max-width: 560px; }

  .eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    color: var(--scan);
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
  }
  .eyebrow::before {
    content: "";
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--scan);
    box-shadow: 0 0 8px var(--scan);
  }

  h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.9rem;
    margin: 0 0 8px;
    letter-spacing: -0.01em;
  }
  .subtitle {
    color: var(--muted);
    font-size: 0.95rem;
    line-height: 1.5;
    margin: 0 0 28px;
    max-width: 46ch;
  }

  .panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
  }

  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 18px;
    border-bottom: 1px solid var(--line);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  .dot-row { display: flex; gap: 5px; }
  .dot-row span { width: 7px; height: 7px; border-radius: 50%; background: var(--line); }

  .drop-zone {
    margin: 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    border: 1.5px dashed var(--line);
    border-radius: 10px;
    padding: 36px 20px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .drop-zone:hover, .drop-zone.dragover {
    border-color: var(--scan);
    background: rgba(159, 255, 176, 0.04);
  }
  .drop-zone:focus-visible {
    outline: 2px solid var(--scan);
    outline-offset: 2px;
  }
  .drop-zone p { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .drop-zone .icon { font-size: 1.6rem; margin-bottom: 10px; opacity: 0.7; }
  .drop-zone input { display: none; }

  .stage {
    margin: 0 20px 20px;
    position: relative;
    display: none;
  }
  .stage.active { display: block; }

  .frame {
    position: relative;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--line);
    aspect-ratio: 1 / 1;
    background: #000;
  }
  .frame img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .frame .heatmap {
    position: absolute; inset: 0;
    opacity: 0;
    transition: opacity 0.5s ease;
  }
  .frame .heatmap.show { opacity: 0.92; }

  .scanline {
    position: absolute;
    left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--scan), transparent);
    box-shadow: 0 0 12px 2px var(--scan);
    top: 0;
    display: none;
  }
  .scanline.active {
    display: block;
    animation: sweep 1.4s linear infinite;
  }
  @keyframes sweep {
    0% { top: 0%; }
    100% { top: 100%; }
  }
  @media (prefers-reduced-motion: reduce) {
    .scanline.active { animation: none; top: 50%; }
  }

  .status-line {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 12px;
    min-height: 1.2em;
  }
  .status-line.scanning { color: var(--scan); }

  .verdict {
    margin-top: 16px;
    display: none;
    align-items: center;
    gap: 16px;
  }
  .verdict.show { display: flex; }

  .stamp {
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    font-size: 0.95rem;
    letter-spacing: 0.08em;
    padding: 8px 14px;
    border: 2px solid currentColor;
    border-radius: 6px;
    transform: rotate(-3deg);
    text-transform: uppercase;
    white-space: nowrap;
  }
  .stamp.real { color: var(--real); }
  .stamp.fake { color: var(--fake); }

  .confidence-wrap { flex: 1; }
  .confidence-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
  }
  .gauge {
    height: 6px;
    background: var(--line);
    border-radius: 3px;
    overflow: hidden;
  }
  .gauge-fill {
    height: 100%;
    width: 0%;
    border-radius: 3px;
    transition: width 0.7s ease;
  }
  .gauge-fill.real { background: var(--real); }
  .gauge-fill.fake { background: var(--fake); }

  .reset-btn {
    margin-top: 20px;
    display: none;
    background: none;
    border: 1px solid var(--line);
    color: var(--muted);
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    padding: 8px 14px;
    border-radius: 6px;
    cursor: pointer;
  }
  .reset-btn.show { display: inline-block; }
  .reset-btn:hover { border-color: var(--scan); color: var(--scan); }
  .reset-btn:focus-visible { outline: 2px solid var(--scan); outline-offset: 2px; }

  .note {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 22px;
    line-height: 1.5;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">Model online · ResNet18 + Grad-CAM</div>
  <h1>Deepfake Detector</h1>
  <p class="subtitle">Upload a face photo. The model flags it real or fake, and shows the exact pixels it based that verdict on.</p>

  <div class="panel">
    <div class="panel-header">
      <span>analysis.console</span>
      <span class="dot-row"><span></span><span></span><span></span></span>
    </div>

    <label class="drop-zone" id="dropZone" tabindex="0">
      <div class="icon">&#9678;</div>
      <p><strong>Click to upload</strong> or drag a photo here</p>
      <input type="file" id="fileInput" accept="image/*">
    </label>

    <div class="stage" id="stage">
      <div class="frame">
        <img id="previewImg" src="" alt="Uploaded photo">
        <img class="heatmap" id="heatmapImg" src="" alt="Model attention heatmap">
        <div class="scanline" id="scanline"></div>
      </div>
      <div class="status-line" id="statusLine"></div>
      <div class="verdict" id="verdict">
        <div class="stamp" id="stamp">&mdash;</div>
        <div class="confidence-wrap">
          <div class="confidence-label"><span>confidence</span><span id="confPct">0%</span></div>
          <div class="gauge"><div class="gauge-fill" id="gaugeFill"></div></div>
        </div>
      </div>
      <button class="reset-btn" id="resetBtn">&#8634; analyze another</button>
    </div>
  </div>

  <p class="note">Trained on the 140k Real-and-Fake-Faces dataset &middot; 99% test accuracy, 0.999 ROC-AUC. A portfolio project, not a forensic-grade tool &mdash; see the README for known limitations.</p>
</div>

<script>
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const stage = document.getElementById('stage');
const previewImg = document.getElementById('previewImg');
const heatmapImg = document.getElementById('heatmapImg');
const scanline = document.getElementById('scanline');
const statusLine = document.getElementById('statusLine');
const verdict = document.getElementById('verdict');
const stamp = document.getElementById('stamp');
const confPct = document.getElementById('confPct');
const gaugeFill = document.getElementById('gaugeFill');
const resetBtn = document.getElementById('resetBtn');

['dragover', 'dragenter'].forEach(evt =>
  dropZone.addEventListener(evt, e => { e.preventDefault(); dropZone.classList.add('dragover'); })
);
['dragleave', 'drop'].forEach(evt =>
  dropZone.addEventListener(evt, e => { e.preventDefault(); dropZone.classList.remove('dragover'); })
);
dropZone.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});
resetBtn.addEventListener('click', () => {
  dropZone.style.display = 'flex';
  stage.classList.remove('active');
  heatmapImg.classList.remove('show');
  verdict.classList.remove('show');
  resetBtn.classList.remove('show');
  fileInput.value = '';
});

function handleFile(file) {
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    dropZone.style.display = 'none';
    stage.classList.add('active');
    heatmapImg.classList.remove('show');
    verdict.classList.remove('show');
    resetBtn.classList.remove('show');
    scanline.classList.add('active');
    statusLine.textContent = 'analyzing...';
    statusLine.classList.add('scanning');
    runPrediction(file);
  };
  reader.readAsDataURL(file);
}

function runPrediction(file) {
  const formData = new FormData();
  formData.append('photo', file);

  fetch('/predict', { method: 'POST', body: formData })
    .then(r => r.json())
    .then(data => {
      scanline.classList.remove('active');
      if (data.error) {
        statusLine.textContent = 'error: ' + data.error;
        statusLine.classList.remove('scanning');
        resetBtn.classList.add('show');
        return;
      }
      heatmapImg.src = 'data:image/png;base64,' + data.heatmap;
      heatmapImg.classList.add('show');
      statusLine.textContent = 'analysis complete';
      statusLine.classList.remove('scanning');

      stamp.textContent = data.label === 'fake' ? 'flagged: fake' : 'verified: real';
      stamp.className = 'stamp ' + data.label;
      confPct.textContent = data.confidence + '%';
      gaugeFill.className = 'gauge-fill ' + data.label;
      requestAnimationFrame(() => { gaugeFill.style.width = data.confidence + '%'; });

      verdict.classList.add('show');
      resetBtn.classList.add('show');
    })
    .catch(err => {
      scanline.classList.remove('active');
      statusLine.textContent = 'error: could not reach the server';
      statusLine.classList.remove('scanning');
      resetBtn.classList.add('show');
    });
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE_TEMPLATE)


if __name__ == "__main__":
    app.run(debug=False, port=5000)