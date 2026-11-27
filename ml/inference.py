"""
AeroVision AI - Model Inference and Prediction Service (Phase D)
Loads verified trained model checkpoints, runs single and batch predictions,
computes top-5 alternatives, and generates Grad-CAM explainability heatmaps (PRD §14.2 & §16.3).
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
from ml.models import build_model
from ml.data import IMAGENET_MEAN, IMAGENET_STD
from ml.gradcam import GradCAM

# Application Domain Profile Mappings (PRD §1.1 & §14.2)
DOMAIN_DETAILS = {
    "agricultural": {
        "pillar": "Precision Agriculture",
        "badge_color": "emerald",
        "icon": "sprout",
        "operational_action": "Execute autonomous multi-spectral drone sweep; assess crop vigor, irrigation balance, and field boundary delineation.",
        "visual_rationale": "High-frequency furrow lines, regular plot geometry, and high chlorophyll absorption in green spectrum.",
        "deployment_recommendation": "High frame-rate streaming for real-time autonomous field mapping and targeted pesticide application."
    },
    "airplane": {
        "pillar": "Infrastructure & Aviation",
        "badge_color": "blue",
        "icon": "plane",
        "operational_action": "Monitor tarmac apron occupancy, runway clearances, and asset readiness for flight dispatch.",
        "visual_rationale": "Fuselage symmetry, high-contrast wing silhouettes against apron concrete, and distinct drop shadows.",
        "deployment_recommendation": "Edge deployment for perimeter surveillance and automated aircraft turnaround verification."
    },
    "airport": {
        "pillar": "Infrastructure & Transportation",
        "badge_color": "indigo",
        "icon": "plane-takeoff",
        "operational_action": "Conduct aerodrome runway Foreign Object Debris (FOD) sweeps and perimeter boundary security surveillance.",
        "visual_rationale": "Extensive paved runways, parallel taxiways, terminal footprints, and expansive clearance margins.",
        "deployment_recommendation": "Wide-angle high-altitude UAV sweeps requiring high accuracy to isolate tarmac anomalies."
    },
    "baseballdiamond": {
        "pillar": "Urban Planning",
        "badge_color": "cyan",
        "icon": "map-pin",
        "operational_action": "Update municipal recreational space cadastre and monitor civic turf maintenance requirements.",
        "visual_rationale": "Characteristic 90-degree fan-shaped soil infield contrasted with circular green outfield turf.",
        "deployment_recommendation": "Routine urban cadastre mapping; low latency requirement."
    },
    "beach": {
        "pillar": "Disaster Management & Environment",
        "badge_color": "amber",
        "icon": "waves",
        "operational_action": "Survey coastal shoreline erosion, assess rip current corridors, and plan storm-surge flood barriers.",
        "visual_rationale": "Diffuse sand-water interface, wave foam texture, and high natural reflectance gradations.",
        "deployment_recommendation": "Storm disaster reconnaissance for fast evacuation route access assessment."
    },
    "buildings": {
        "pillar": "Urban Planning & Smart Cities",
        "badge_color": "purple",
        "icon": "building",
        "operational_action": "Audit building density, detect unpermitted construction, and assess urban heat island contributors.",
        "visual_rationale": "Dense orthogonal roofline contours, rectilinear shadow casts, and structured spacing.",
        "deployment_recommendation": "Edge-based 3D reconstruction and urban zoning compliance verification."
    },
    "chaparral": {
        "pillar": "Disaster Management & Wildfire",
        "badge_color": "orange",
        "icon": "flame",
        "operational_action": "Evaluate dry fuel load index, map firebreak boundaries, and guide wildfire suppression drops.",
        "visual_rationale": "Irregular scrub vegetation clumps, exposed arid soil, and low canopy density.",
        "deployment_recommendation": "Real-time thermal and RGB drone surveillance along active wildfire perimeters."
    },
    "denseresidential": {
        "pillar": "Urban Planning & Housing",
        "badge_color": "violet",
        "icon": "home",
        "operational_action": "Map demographic housing density, plan emergency evacuation routes, and assess rooftop solar capacity.",
        "visual_rationale": "Tightly packed rectilinear rooflines, uniform access road grids, and repetitive lot geometry.",
        "deployment_recommendation": "Municipal smart-city planning and post-disaster structural integrity screening."
    },
    "forest": {
        "pillar": "Environmental & Disaster Monitoring",
        "badge_color": "green",
        "icon": "trees",
        "operational_action": "Screen for illegal logging, monitor canopy disease spread, and compute biomass carbon reserves.",
        "visual_rationale": "Continuous stochastic texture, irregular canopy shadowing, and deep chlorophyll absorption.",
        "deployment_recommendation": "Long-endurance autonomous UAV patrol for biodiversity protection and fire watch."
    },
    "freeway": {
        "pillar": "Critical Infrastructure",
        "badge_color": "slate",
        "icon": "navigation",
        "operational_action": "Monitor traffic congestion choke points, detect accident blockages, and inspect asphalt surface condition.",
        "visual_rationale": "Continuous dual-carriageway ribbons, lane dividers, medians, and linear vehicle clusters.",
        "deployment_recommendation": "High-speed highway patrol UAV processing frames at >60 FPS for real-time tracking."
    },
    "golfcourse": {
        "pillar": "Urban Planning & Water Resources",
        "badge_color": "teal",
        "icon": "flag",
        "operational_action": "Audit irrigation water consumption, map turfgrass health, and evaluate green corridor connectivity.",
        "visual_rationale": "Curvilinear fairway greens, circular sand bunkers, and artificial water hazard ponds.",
        "deployment_recommendation": "Periodic automated orthomosaic generation for environmental resource accounting."
    },
    "harbor": {
        "pillar": "Maritime & Infrastructure",
        "badge_color": "sky",
        "icon": "anchor",
        "operational_action": "Inspect dock utilization, track cargo vessel berthing, and detect coastal petrochemical spills.",
        "visual_rationale": "Linear pier finger piers, water-land boundary contrast, and moored vessel geometries.",
        "deployment_recommendation": "Port authority edge surveillance for maritime security and logistics tracking."
    },
    "intersection": {
        "pillar": "Smart Cities & Traffic",
        "badge_color": "blue",
        "icon": "split",
        "operational_action": "Optimize traffic light timing, assess pedestrian crossing safety, and manage peak flow bottlenecks.",
        "visual_rationale": "Perpendicular or crossroad road junctions, pedestrian crosswalk striping, and turning lanes.",
        "deployment_recommendation": "Low-altitude hovering drone for intelligent traffic signal coordination."
    },
    "mediumresidential": {
        "pillar": "Urban Planning",
        "badge_color": "indigo",
        "icon": "home",
        "operational_action": "Assess suburban zoning density, green space allocation, and municipal utility reach.",
        "visual_rationale": "Moderate lot separation, curved cul-de-sac streets, individual gardens, and detached homes.",
        "deployment_recommendation": "Urban expansion monitoring and neighborhood utility surveying."
    },
    "mobilehomepark": {
        "pillar": "Disaster Preparedness & Housing",
        "badge_color": "amber",
        "icon": "alert-triangle",
        "operational_action": "Identify high-vulnerability housing units for extreme storm warnings and emergency shelters.",
        "visual_rationale": "High-density elongated rectangular trailers arranged in parallel rows with minimal spacing.",
        "deployment_recommendation": "Pre-storm and post-hurricane rapid reconnaissance for emergency assistance."
    },
    "overpass": {
        "pillar": "Infrastructure Inspection",
        "badge_color": "red",
        "icon": "git-commit",
        "operational_action": "Detect concrete structural cracking, inspect bridge abutments, and ensure clearance heights.",
        "visual_rationale": "Multi-level roadway crossings, elevated shadow casting onto surface below, and concrete piers.",
        "deployment_recommendation": "Close-proximity UAV inspection using high-resolution localized saliency."
    },
    "parkinglot": {
        "pillar": "Commercial & Municipal Intelligence",
        "badge_color": "gray",
        "icon": "square",
        "operational_action": "Measure commercial retail activity index and detect illegal vehicle dumping or overflow.",
        "visual_rationale": "Expansive asphalt surface, white/yellow stall striping grids, and repetitive rectangular cars.",
        "deployment_recommendation": "Autonomous aerial parking lot capacity estimation and commercial traffic flow."
    },
    "river": {
        "pillar": "Disaster Management & Hydrology",
        "badge_color": "blue",
        "icon": "droplet",
        "operational_action": "Monitor flood levee integrity, detect riverbank erosion, and trace industrial effluent discharge.",
        "visual_rationale": "Natural meandering curvilinear waterway, distinct water specular reflectance, and riparian banks.",
        "deployment_recommendation": "Emergency drone flight along river corridor for early flood warning alerts."
    },
    "runway": {
        "pillar": "Aviation & Critical Infrastructure",
        "badge_color": "emerald",
        "icon": "move",
        "operational_action": "Verify clear approach corridors, inspect tarmac micro-cracks, and detect runway incursions.",
        "visual_rationale": "Long, wide linear paved stretch, high-contrast centerline stripes, and clear threshold markings.",
        "deployment_recommendation": "Automated runway inspection drone operating before commercial flight windows."
    },
    "sparseresidential": {
        "pillar": "Rural Development & Zoning",
        "badge_color": "stone",
        "icon": "map",
        "operational_action": "Monitor agricultural-residential boundary encroachment and rural wildfire defensible space.",
        "visual_rationale": "Isolated houses on expansive acreage, natural vegetative borders, and private driveways.",
        "deployment_recommendation": "Defensible space compliance auditing in wildland-urban interface (WUI) zones."
    },
    "storagetanks": {
        "pillar": "Industrial Safety & Hazardous Materials",
        "badge_color": "rose",
        "icon": "database",
        "operational_action": "Inspect petrochemical tank roof seals, audit containment bund walls, and check safety clearances.",
        "visual_rationale": "Cylindrical circular geometry, concentric roof features, and uniform circular shadows.",
        "deployment_recommendation": "High-risk hazardous materials inspection preventing toxic leakage and explosion risk."
    },
    "tenniscourt": {
        "pillar": "Municipal Amenities",
        "badge_color": "emerald",
        "icon": "activity",
        "operational_action": "Track community athletic infrastructure maintenance and public asset allocation.",
        "visual_rationale": "Distinct rectangular boundary with service boxes, perimeter netting, and high-contrast court paint.",
        "deployment_recommendation": "Automated municipal inventory survey."
    }
}

DOMAIN_MAPPINGS = {k: f"{v['pillar']} — {v['operational_action'][:60]}..." for k, v in DOMAIN_DETAILS.items()}

# Cache loaded models in memory for high-performance interactive inference
MODEL_CACHE = {}


def get_cached_model(
    dataset_name: str,
    experiment_id: str,
    architecture: str,
    device: str = "cpu"
) -> Tuple[torch.nn.Module, List[str]]:
    """
    Retrieves or loads model checkpoint into memory cache.
    """
    cache_key = f"{dataset_name}_{experiment_id}_{architecture}_{device}"
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    model_dir = PROJECT_ROOT / "models" / dataset_name / experiment_id / architecture
    best_pth = model_dir / "best_model.pth"
    c2i_pth = model_dir / "class_to_index.json"

    if not best_pth.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {best_pth}")
    if not c2i_pth.exists():
        raise FileNotFoundError(f"Class mapping not found at: {c2i_pth}")

    with open(c2i_pth, "r", encoding="utf-8") as f:
        c2i = json.load(f)

    # Sort class names by index
    class_names = [k for k, _ in sorted(c2i.items(), key=lambda x: x[1])]
    num_classes = len(class_names)

    model = build_model(architecture, num_classes=num_classes, pretrained=False)
    state = torch.load(best_pth, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    MODEL_CACHE[cache_key] = (model, class_names)
    return model, class_names


def predict_single_image(
    image_path: str,
    dataset_name: str,
    experiment_id: str,
    architecture: str,
    generate_cam: bool = True,
    device: Optional[str] = None
) -> Dict[str, Any]:
    """
    Runs classification inference on an input image, returning predictions, top-5, and Grad-CAM.
    """
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model, class_names = get_cached_model(dataset_name, experiment_id, architecture, device=dev)

    orig_img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    input_tensor = transform(orig_img).unsqueeze(0).to(dev)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top5_indices = probs.argsort()[-5:][::-1]
    top5 = []
    for idx in top5_indices:
        cname = class_names[idx]
        p_val = float(probs[idx])
        top5.append({
            "class_name": cname,
            "class_index": int(idx),
            "confidence_pct": round(p_val * 100, 2),
            "probability": round(p_val, 4)
        })

    primary = top5[0]
    is_low_conf = primary["probability"] < 0.50
    domain_hint = DOMAIN_MAPPINGS.get(primary["class_name"].lower(), "General Aerial Scene Classification")

    gradcam_rel_path = None
    pure_heatmap_rel_path = None
    saliency_diagnostics = None

    if generate_cam:
        try:
            cam_engine = GradCAM(model, architecture, device=dev)
            heatmap, pred_idx, _ = cam_engine.generate_cam(input_tensor)
            overlay = cam_engine.overlay_heatmap(orig_img, heatmap)
            saliency_diagnostics = cam_engine.compute_saliency_metrics(heatmap)

            cam_save_dir = PROJECT_ROOT / "static" / "uploads" / "gradcam"
            cam_save_dir.mkdir(parents=True, exist_ok=True)

            cam_filename = f"cam_{Path(image_path).stem}_{architecture}.png"
            cam_save_path = cam_save_dir / cam_filename
            overlay.save(cam_save_path)
            gradcam_rel_path = f"/static/uploads/gradcam/{cam_filename}"

            # Save pure heatmap representation
            pure_filename = f"heat_{Path(image_path).stem}_{architecture}.png"
            pure_path = cam_save_dir / pure_filename
            w, h = orig_img.size
            h_img = Image.fromarray((heatmap * 255).astype("uint8")).resize((w, h), Image.Resampling.BILINEAR)
            try:
                import matplotlib as mpl
                cmap = mpl.colormaps["jet"]
            except Exception:
                from matplotlib import cm
                cmap = cm.get_cmap("jet")
            colored_h = (cmap(np.array(h_img) / 255.0)[:, :, :3] * 255).astype("uint8")
            Image.fromarray(colored_h).save(pure_path)
            pure_heatmap_rel_path = f"/static/uploads/gradcam/{pure_filename}"
        except Exception as e:
            print(f"Warning: Grad-CAM generation failed: {e}")

    # Domain profile & operational recommendations
    class_key = primary["class_name"].lower()
    domain_meta = DOMAIN_DETAILS.get(class_key, {
        "pillar": "General Aerial Classification",
        "badge_color": "slate",
        "icon": "satellite",
        "operational_action": "Standard aerial inventory recording. Cross-verify multi-spectral bands if ambiguous.",
        "visual_rationale": "High-level feature clustering across spatial convolutional filters.",
        "deployment_recommendation": "Standard UAV survey profile."
    })

    # Edge UAV flight feasibility profile
    arch_perf = {
        "ResNet50": {"latency_ms": 6.98, "fps": 143.3, "footprint_mb": 90.2, "tier": "High Performance Host / Jetson Orin"},
        "VGG16": {"latency_ms": 98.60, "fps": 10.1, "footprint_mb": 512.5, "tier": "Server / High-Compute Payload Only"},
        "EfficientNet-B0": {"latency_ms": 9.12, "fps": 109.7, "footprint_mb": 15.7, "tier": "Edge-Optimal (Jetson Nano / Raspberry Pi 5)"}
    }
    perf = arch_perf.get(architecture, {"latency_ms": 15.0, "fps": 66.7, "footprint_mb": 50.0, "tier": "Standard Edge"})

    return {
        "predicted_class": primary["class_name"],
        "confidence_pct": primary["confidence_pct"],
        "confidence_score": primary["probability"],
        "is_low_confidence": is_low_conf,
        "low_confidence_warning": (
            "Low prediction confidence (< 50%). Image may exhibit high occlusion, anomalous lighting, "
            "or characteristics outside the benchmark distribution." if is_low_conf else None
        ),
        "domain_profile_hint": domain_hint,
        "domain_details": domain_meta,
        "saliency_diagnostics": saliency_diagnostics,
        "edge_feasibility": perf,
        "top5_alternatives": top5,
        "gradcam_url": gradcam_rel_path,
        "pure_heatmap_url": pure_heatmap_rel_path,
        "model_architecture": architecture,
        "dataset_name": dataset_name,
        "experiment_id": experiment_id
    }

