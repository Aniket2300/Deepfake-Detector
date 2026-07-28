
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms, models, datasets

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["fake", "real"]  # must match train_data.classes order from training
MODEL_PATH = "models/deepfake_resnet18.pt"
TEST_DIR = "data/real_vs_fake_cropped/real-vs-fake/test"
OUT_DIR = "gradcam_outputs"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# For displaying the original image without normalization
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
    """
    Grad-CAM works by hooking into the last convolutional layer (layer4 in ResNet18) —
    the last point in the network where spatial information (which pixel is where) is
    still preserved, before it gets flattened into a single feature vector.

    Mechanics:
    1. Forward pass: capture the activations (feature maps) coming out of layer4.
    2. Backward pass: capture the gradients of the predicted class's score w.r.t.
       those same activations. A large gradient means "this feature map region
       mattered a lot for this prediction."
    3. Average each feature map's gradient into a single importance weight, then do
       a weighted sum of the feature maps. Positive-only (ReLU) because we only
       care about pixels that pushed the prediction UP, not down.
    4. Upsample that low-res importance map back to 224x224 and overlay it as a heatmap.
    """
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

    def generate(self, input_tensor, class_idx=None):
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # Global-average-pool the gradients -> one importance weight per channel
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        probs = torch.softmax(output, dim=1)[0]
        return cam, class_idx, probs.detach().cpu().numpy()


def overlay_heatmap(image_tensor, cam):
    img = denormalize(image_tensor.clone().detach()).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]  # drop alpha
    overlay = 0.55 * img + 0.45 * heatmap
    return img, overlay


def run_on_image(model, gradcam, image_path, save_name):
    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)
    input_tensor.requires_grad_()

    cam, pred_idx, probs = gradcam.generate(input_tensor)
    orig, overlay = overlay_heatmap(input_tensor[0], cam)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(orig)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Pred: {CLASS_NAMES[pred_idx]} ({probs[pred_idx]*100:.1f}%)")
    axes[1].axis("off")
    plt.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, save_name)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}  |  predicted={CLASS_NAMES[pred_idx]}  "
          f"fake={probs[0]:.3f} real={probs[1]:.3f}")


def main():
    model = load_model()
    gradcam = GradCAM(model, model.layer4[-1])  # last block of layer4

    if len(sys.argv) > 1:
        # Single image mode
        image_path = sys.argv[1]
        run_on_image(model, gradcam, image_path, "single_image_gradcam.png")
        return

    # Batch mode: sample a few random images from the test set
    test_data = datasets.ImageFolder(TEST_DIR)
    samples = random.sample(test_data.samples, min(6, len(test_data.samples)))

    for i, (path, _) in enumerate(samples):
        run_on_image(model, gradcam, path, f"sample_{i}_gradcam.png")


if __name__ == "__main__":
    main()