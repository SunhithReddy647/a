"""
AeroVision AI - Grad-CAM Explainability Engine (Phase B)
Generates visual class activation maps for ResNet50, VGG16, and EfficientNet-B0 according to PRD §14.
"""

from typing import Tuple, Optional, Dict, Any
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.cm as cm

from ml.models import get_gradcam_target_layer


class GradCAM:
    """
    Computes Gradient-weighted Class Activation Mapping (Grad-CAM) for CNN architectures.
    """

    def __init__(self, model: nn.Module, architecture: str, device: str = "cpu"):
        self.model = model.to(device)
        self.model.eval()
        self.architecture = architecture
        self.device = device
        self.target_layer = get_gradcam_target_layer(model, architecture)

        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach().clone()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach().clone()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generates Grad-CAM heatmap for a single input tensor of shape [1, 3, H, W].
        Returns:
            cam_map: 2D numpy array [H, W] normalized to [0, 1]
            predicted_class: integer index
            confidence: float probability
        """
        input_tensor = input_tensor.to(self.device)
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        pred_idx = int(torch.argmax(logits, dim=1).item())
        confidence = float(probs[0, pred_idx].item())

        if target_class_idx is None:
            target_class_idx = pred_idx

        # Backward pass on target class score
        score = logits[0, target_class_idx]
        score.backward()

        # Global average pooling of gradients
        # activations: [1, C, H_feat, W_feat], gradients: [1, C, H_feat, W_feat]
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations[0]

        for i in range(activations.shape[0]):
            activations[i, :, :] *= pooled_gradients[i]

        heatmap = torch.sum(activations, dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)  # ReLU

        max_val = np.max(heatmap)
        if max_val > 1e-8:
            heatmap = heatmap / max_val
        else:
            heatmap = np.zeros_like(heatmap)

        return heatmap, pred_idx, confidence

    def overlay_heatmap(
        self,
        original_image: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap_name: str = "jet"
    ) -> Image.Image:
        """
        Resize heatmap to image size, apply colormap, and alpha-blend with original image.
        """
        w, h = original_image.size
        # Resize heatmap
        h_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        h_norm = np.array(h_img) / 255.0

        # Apply colormap
        try:
            import matplotlib as mpl
            cmap = mpl.colormaps[colormap_name]
        except Exception:
            cmap = cm.get_cmap(colormap_name)

        colored_heatmap = cmap(h_norm)[:, :, :3]  # RGB
        colored_heatmap = (colored_heatmap * 255).astype(np.uint8)

        orig_np = np.array(original_image.convert("RGB"))
        blended = (alpha * colored_heatmap + (1.0 - alpha) * orig_np).astype(np.uint8)
        return Image.fromarray(blended)

    @staticmethod
    def compute_saliency_metrics(heatmap: np.ndarray) -> Dict[str, Any]:
        """
        Computes spatial explainability metrics on the Grad-CAM activation map:
        - peak location (quadrant and coordinates)
        - salient ROI coverage ratio (% of image strongly influencing model)
        - dispersion / focus score (compact vs diffused attention)
        """
        h, w = heatmap.shape
        peak_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        peak_y, peak_x = int(peak_idx[0]), int(peak_idx[1])
        norm_y = peak_y / max(h - 1, 1)
        norm_x = peak_x / max(w - 1, 1)

        # Determine quadrant
        if 0.35 <= norm_y <= 0.65 and 0.35 <= norm_x <= 0.65:
            quadrant = "Center-Focused Core"
        elif norm_y < 0.5 and norm_x < 0.5:
            quadrant = "Northwest (Top-Left Sector)"
        elif norm_y < 0.5 and norm_x >= 0.5:
            quadrant = "Northeast (Top-Right Sector)"
        elif norm_y >= 0.5 and norm_x < 0.5:
            quadrant = "Southwest (Bottom-Left Sector)"
        else:
            quadrant = "Southeast (Bottom-Right Sector)"

        # Salient coverage: proportion with activation > 0.5
        salient_mask = heatmap > 0.5
        coverage_pct = round(float(np.mean(salient_mask)) * 100, 1)
        mean_act = float(np.mean(heatmap))

        focus_verdict = (
            "Highly Targeted Local Focus" if coverage_pct < 20 else (
                "Moderately Distributed Regional Context" if coverage_pct < 45 else "Broad Global Scene Saliency"
            )
        )

        return {
            "peak_quadrant": quadrant,
            "peak_norm_coords": [round(norm_x, 2), round(norm_y, 2)],
            "salient_coverage_pct": coverage_pct,
            "focus_verdict": focus_verdict,
            "mean_activation": round(mean_act, 3)
        }


def save_gradcam_visualization(
    model: nn.Module,
    architecture: str,
    image_path: str,
    output_path: str,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Utility to load image, compute Grad-CAM, save overlay and metadata.
    """
    import torchvision.transforms as transforms
    from ml.data import IMAGENET_MEAN, IMAGENET_STD

    orig_img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    tensor = transform(orig_img).unsqueeze(0)

    cam_engine = GradCAM(model, architecture, device=device)
    heatmap, pred_idx, conf = cam_engine.generate_cam(tensor)
    overlay = cam_engine.overlay_heatmap(orig_img, heatmap)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out_p)

    return {
        "output_path": str(out_p),
        "predicted_class_index": pred_idx,
        "confidence": conf
    }
