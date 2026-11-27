"""
AeroVision AI - Web Application & Research Platform (Phase D)
Flask Backend implementing public research pages, interactive classification with Grad-CAM,
and the Research Workspace according to PRD §16, §19, and Mandatory Fixtures.
"""

import os
import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

from flask import (
    Flask, render_template, request, jsonify, redirect, url_for,
    send_from_directory, send_file, flash, abort
)
from werkzeug.utils import secure_filename

PROJECT_ROOT = Path(__file__).resolve().parent

# Database & Services
from db import init_db, sync_disk_artifacts_to_db, get_db_connection
from services.hardware import get_hardware_profile
from services.artifact_manager import ArtifactManager
from services.pdf_report import generate_experiment_pdf
from ml.models import SUPPORTED_ARCHITECTURES
from ml.inference import predict_single_image

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "aerovision_ai_secret_key_2026")

UPLOAD_DIR = PROJECT_ROOT / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB limit

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS


# Initialize database and sync existing trained artifacts upon start
with app.app_context():
    init_db()
    sync_disk_artifacts_to_db()


# ==============================================================================
# Helper Functions to Query Real Artifacts from Disk & SQLite
# ==============================================================================

def get_all_datasets_data() -> List[Dict[str, Any]]:
    """Retrieve verified dataset summaries from disk."""
    datasets = []
    manifests_dir = PROJECT_ROOT / "datasets" / "manifests"
    if manifests_dir.exists():
        for d in manifests_dir.iterdir():
            if not d.is_dir():
                continue
            sum_p = d / "dataset_summary.json"
            if sum_p.exists():
                with open(sum_p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    datasets.append(data)
    return datasets


def get_all_experiments_data() -> List[Dict[str, Any]]:
    """Retrieve parent experiment metadata and comparison results from disk."""
    experiments = []
    metrics_root = PROJECT_ROOT / "metrics"
    if not metrics_root.exists():
        return experiments

    for d_dir in metrics_root.iterdir():
        if not d_dir.is_dir():
            continue
        dataset_name = d_dir.name
        for exp_dir in d_dir.iterdir():
            if not exp_dir.is_dir():
                continue
            exp_id = exp_dir.name
            comp_dir = exp_dir / "comparison"
            comp_p = comp_dir / "all_models_comparison.json"
            best_p = comp_dir / "best_model_summary.json"

            models_list = []
            best_model_info = None

            if comp_p.exists():
                with open(comp_p, "r", encoding="utf-8") as f:
                    models_list = json.load(f)
            if best_p.exists():
                with open(best_p, "r", encoding="utf-8") as f:
                    best_model_info = json.load(f)

            # Check if all 3 completed
            completed_count = sum(1 for m in models_list if m.get("verified"))
            status = "COMPLETED" if completed_count == 3 else ("PARTIAL" if completed_count > 0 else "RUNNING")

            experiments.append({
                "experiment_id": exp_id,
                "dataset_name": dataset_name,
                "dataset_display": dataset_name.replace("_", " ").title(),
                "status": status,
                "completed_models": completed_count,
                "total_models": 3,
                "models": models_list,
                "best_model": best_model_info,
                "created_at": datetime.fromtimestamp(exp_dir.stat().st_ctime).strftime("%Y-%m-%d %H:%M")
            })

    # Sort descending by completed status then experiment date
    experiments.sort(key=lambda x: (1 if x.get("best_model") else 0, x["experiment_id"]), reverse=True)
    return experiments


def get_featured_results() -> Dict[str, Any]:
    """Retrieve featured benchmark numbers from actual saved experiments."""
    exps = get_all_experiments_data()
    # Filter for experiments that have completed benchmark models
    valid_exps = [e for e in exps if e.get("best_model") or e.get("completed_models", 0) > 0]
    if not valid_exps:
        return {
            "has_data": False,
            "best_acc": "N/A",
            "best_f1": "N/A",
            "best_arch": "Pending Training",
            "best_fps": "N/A",
            "experiment_id": None,
            "models_comparison": []
        }

    # Primary experiment is the first with best_model, or the first valid
    primary = next((e for e in valid_exps if e.get("best_model")), valid_exps[0])
    best_info = primary.get("best_model") or {}
    best_c = best_info.get("best_classification_model") or {}
    best_d = best_info.get("best_deployment_candidate") or {}

    # If best_model summary is not available, fallback to highest accuracy from models list
    if not best_c and primary.get("models"):
        verified_models = [m for m in primary["models"] if m.get("verified")]
        if verified_models:
            best_model_obj = max(verified_models, key=lambda m: m.get("accuracy", 0))
            best_c = {
                "architecture": best_model_obj.get("architecture", "N/A"),
                "accuracy": best_model_obj.get("accuracy", 0),
                "macro_f1": best_model_obj.get("macro_f1", 0)
            }
            fastest_model_obj = max(verified_models, key=lambda m: m.get("throughput_fps", 0))
            best_d = {
                "architecture": fastest_model_obj.get("architecture", "N/A"),
                "throughput_fps": fastest_model_obj.get("throughput_fps", 0)
            }

    return {
        "has_data": True,
        "experiment_id": primary["experiment_id"],
        "dataset_name": primary["dataset_display"],
        "best_arch": best_c.get("architecture", "N/A"),
        "best_acc": f"{best_c['accuracy']*100:.2f}%" if "accuracy" in best_c else "N/A",
        "best_f1": f"{best_c['macro_f1']*100:.2f}%" if "macro_f1" in best_c else "N/A",
        "best_fps": f"{best_d['throughput_fps']:.1f} FPS" if "throughput_fps" in best_d else "N/A",
        "models_comparison": primary.get("models", [])
    }


# ==============================================================================
# Public Website Routes (Fixture 4 & Fixture 5)
# ==============================================================================

@app.route("/")
def home():
    """Public Landing Page (Fixture 5: GET / must NOT display Dashboard)."""
    featured = get_featured_results()
    datasets = get_all_datasets_data()
    return render_template("home.html", featured=featured, datasets=datasets, active_page="home")


@app.route("/about")
def about():
    """About Page: Research background, datasets, architectures, methodology, real performance overview."""
    featured = get_featured_results()
    datasets = get_all_datasets_data()
    return render_template("about.html", featured=featured, datasets=datasets, active_page="about")


@app.route("/classify", methods=["GET", "POST"])
def classify():
    """Image Classification Page: Single/batch prediction with Grad-CAM visualization."""
    experiments = get_all_experiments_data()
    result = None
    selected_dataset = request.form.get("dataset", "uc_merced")
    selected_exp = request.form.get("experiment_id", "")
    selected_arch = request.form.get("architecture", "ResNet50")

    # Pick default experiment if none selected
    if not selected_exp and experiments:
        for e in experiments:
            if e["dataset_name"] == selected_dataset:
                selected_exp = e["experiment_id"]
                break
        if not selected_exp and experiments:
            selected_exp = experiments[0]["experiment_id"]

    if request.method == "POST":
        file = request.files.get("image")
        sample_choice = request.form.get("sample_choice", "").strip()

        if file and file.filename and allowed_file(file.filename):
            fname = secure_filename(file.filename)
            upload_path = UPLOAD_DIR / fname
            file.save(upload_path)

            try:
                result = predict_single_image(
                    image_path=str(upload_path),
                    dataset_name=selected_dataset,
                    experiment_id=selected_exp,
                    architecture=selected_arch,
                    generate_cam=True
                )
                result["uploaded_image_url"] = f"/static/uploads/{fname}"
            except Exception as e:
                flash(f"Classification inference error: {str(e)}", "error")
        elif sample_choice:
            sample_src = PROJECT_ROOT / "static" / "samples" / f"{sample_choice}_sample.jpg"
            if sample_src.exists():
                import shutil
                fname = f"sample_{sample_choice}.jpg"
                upload_path = UPLOAD_DIR / fname
                shutil.copy(sample_src, upload_path)
                try:
                    result = predict_single_image(
                        image_path=str(upload_path),
                        dataset_name=selected_dataset,
                        experiment_id=selected_exp,
                        architecture=selected_arch,
                        generate_cam=True
                    )
                    result["uploaded_image_url"] = f"/static/uploads/{fname}"
                except Exception as e:
                    flash(f"Classification inference error: {str(e)}", "error")
            else:
                flash("Selected sample image not found.", "warning")
        else:
            flash("Please provide a valid image file (JPG, PNG, or TIF) or select a sample.", "warning")

    return render_template(
        "classify.html",
        experiments=experiments,
        selected_dataset=selected_dataset,
        selected_exp=selected_exp,
        selected_arch=selected_arch,
        result=result,
        active_page="classify"
    )


@app.route("/contact", methods=["GET", "POST"])
def contact():
    """Contact Page: Professional research enquiry form."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        subject = request.form.get("subject", "").strip()
        message = request.form.get("message", "").strip()

        if name and email and message:
            conn = get_db_connection()
            conn.execute(
                "INSERT INTO enquiries (name, email, subject, message, created_at) VALUES (?, ?, ?, ?, ?)",
                (name, email, subject, message, datetime.now().isoformat())
            )
            conn.commit()
            conn.close()
            flash("Your research enquiry has been submitted successfully. The AeroVision team will get back to you shortly.", "success")
        else:
            flash("Please fill in all required enquiry fields.", "warning")

    return render_template("contact.html", active_page="contact")


# ==============================================================================
# Research Workspace Routes (Fixture 4 & Fixture 5)
# ==============================================================================

@app.route("/dashboard")
def dashboard():
    """Application / Research Workspace Dashboard & Unified Workbench."""
    experiments = get_all_experiments_data()
    datasets = get_all_datasets_data()
    hardware = get_hardware_profile()
    featured = get_featured_results()

    total_models_trained = sum(e["completed_models"] for e in experiments)
    total_datasets = len(datasets)

    class_reports = []
    if experiments:
        primary = experiments[0]
        rep_p = PROJECT_ROOT / "metrics" / primary["dataset_name"] / primary["experiment_id"] / "ResNet50" / "classification_report.csv"
        if rep_p.exists():
            with open(rep_p, "r", encoding="utf-8") as f:
                class_reports = list(csv.DictReader(f))

    return render_template(
        "dashboard.html",
        experiments=experiments,
        datasets=datasets,
        hardware=hardware,
        featured=featured,
        class_reports=class_reports,
        total_models_trained=total_models_trained,
        total_datasets=total_datasets,
        active_page="dashboard"
    )


@app.route("/datasets")
def datasets():
    """Dataset Explorer."""
    datasets_list = get_all_datasets_data()
    return render_template("datasets.html", datasets=datasets_list, active_page="datasets")


@app.route("/datasets/<id>")
def dataset_detail(id: str):
    """Dataset Detail View."""
    d_dir = PROJECT_ROOT / "datasets" / "manifests" / id
    if not d_dir.exists():
        abort(404, description=f"Dataset manifest '{id}' not found.")

    sum_p = d_dir / "dataset_summary.json"
    dist_p = d_dir / "class_distribution.csv"
    ver_p = d_dir / "split_verification.json"

    summary = {}
    if sum_p.exists():
        with open(sum_p, "r", encoding="utf-8") as f:
            summary = json.load(f)

    distribution = []
    if dist_p.exists():
        with open(dist_p, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            distribution = list(reader)

    verification = {}
    if ver_p.exists():
        with open(ver_p, "r", encoding="utf-8") as f:
            verification = json.load(f)

    return render_template(
        "dataset_detail.html",
        dataset_id=id,
        summary=summary,
        distribution=distribution,
        verification=verification,
        active_page="datasets"
    )


@app.route("/experiments")
def experiments():
    """Experiment Explorer."""
    exp_list = get_all_experiments_data()
    return render_template("experiments.html", experiments=exp_list, active_page="experiments")


@app.route("/experiments/<id>")
def experiment_detail(id: str):
    """Experiment Run Detail: Side-by-side models, curves, and confusion matrix."""
    exp_list = get_all_experiments_data()
    target_exp = next((e for e in exp_list if e["experiment_id"] == id), None)
    if not target_exp:
        abort(404, description=f"Experiment '{id}' not found.")

    dataset_name = target_exp["dataset_name"]
    mgr = ArtifactManager(dataset_name, id)

    # Collect per-model detail files
    model_details = {}
    for arch in ["ResNet50", "VGG16", "EfficientNet-B0"]:
        m_dir = mgr.get_metrics_dir(arch)
        sum_p = m_dir / "metrics_summary.json"
        rep_p = m_dir / "classification_report.csv"
        hist_p = m_dir / "training_history.csv"

        m_data = {}
        if sum_p.exists():
            with open(sum_p, "r", encoding="utf-8") as f:
                m_data = json.load(f)

        reports = []
        if rep_p.exists():
            with open(rep_p, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                reports = list(reader)

        model_details[arch] = {
            "metrics": m_data,
            "classification_report": reports,
            "has_metrics": sum_p.exists()
        }

    return render_template(
        "experiment_detail.html",
        experiment=target_exp,
        model_details=model_details,
        active_page="experiments"
    )


@app.route("/models")
def model_library():
    """Model Library: Filterable catalog of trained and verified weights."""
    experiments = get_all_experiments_data()
    models = []
    models_root = PROJECT_ROOT / "models"

    if models_root.exists():
        for d_dir in models_root.iterdir():
            if not d_dir.is_dir():
                continue
            dataset_name = d_dir.name
            for exp_dir in d_dir.iterdir():
                if not exp_dir.is_dir():
                    continue
                exp_id = exp_dir.name
                for arch_dir in exp_dir.iterdir():
                    if not arch_dir.is_dir():
                        continue
                    arch = arch_dir.name
                    best_pth = arch_dir / "best_model.pth"
                    meta_p = arch_dir / "model_metadata.json"
                    c2i_p = arch_dir / "class_to_index.json"

                    meta = {}
                    if meta_p.exists():
                        with open(meta_p, "r", encoding="utf-8") as f:
                            meta = json.load(f)

                    # Get corresponding metrics summary
                    m_sum_p = PROJECT_ROOT / "metrics" / dataset_name / exp_id / arch / "metrics_summary.json"
                    metrics = {}
                    if m_sum_p.exists():
                        with open(m_sum_p, "r", encoding="utf-8") as f:
                            metrics = json.load(f)

                    models.append({
                        "architecture": arch,
                        "dataset": dataset_name,
                        "dataset_display": dataset_name.replace("_", " ").title(),
                        "experiment_id": exp_id,
                        "best_epoch": meta.get("best_epoch", "N/A"),
                        "accuracy": metrics.get("accuracy"),
                        "macro_f1": metrics.get("macro_f1"),
                        "latency_ms": metrics.get("inference_mean_latency_ms"),
                        "throughput_fps": metrics.get("inference_throughput_fps"),
                        "size_mb": meta.get("file_size_mb", round(best_pth.stat().st_size / (1024*1024), 1) if best_pth.exists() else "N/A"),
                        "params_total": meta.get("parameters", {}).get("total", "N/A"),
                        "verified": best_pth.exists() and best_pth.stat().st_size > 0,
                        "weights_path": f"/artifacts/models/{dataset_name}/{exp_id}/{arch}/best_model.pth"
                    })

    return render_template("model_library.html", models=models, active_page="models")


@app.route("/metrics")
def metrics():
    """Metrics Explorer: In-depth charts and tables for any completed architecture."""
    experiments = get_all_experiments_data()
    selected_dataset = request.args.get("dataset", "uc_merced")
    selected_exp = request.args.get("experiment_id", "")
    selected_arch = request.args.get("architecture", "ResNet50")

    if not selected_exp and experiments:
        for e in experiments:
            if e["dataset_name"] == selected_dataset:
                selected_exp = e["experiment_id"]
                break
        if not selected_exp and experiments:
            selected_exp = experiments[0]["experiment_id"]

    # Load metrics for the selection
    m_dir = PROJECT_ROOT / "metrics" / selected_dataset / selected_exp / selected_arch
    sum_p = m_dir / "metrics_summary.json"
    rep_p = m_dir / "classification_report.csv"
    cm_p = m_dir / "confusion_matrix.csv"
    notes_p = m_dir / "evaluation_notes.txt"

    metrics_data = {}
    if sum_p.exists():
        with open(sum_p, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    class_reports = []
    if rep_p.exists():
        with open(rep_p, "r", encoding="utf-8") as f:
            class_reports = list(csv.DictReader(f))

    eval_notes = ""
    if notes_p.exists():
        with open(notes_p, "r", encoding="utf-8") as f:
            eval_notes = f.read()

    return render_template(
        "metrics.html",
        experiments=experiments,
        selected_dataset=selected_dataset,
        selected_exp=selected_exp,
        selected_arch=selected_arch,
        metrics=metrics_data,
        class_reports=class_reports,
        classification_rows=class_reports,
        eval_notes=eval_notes,
        evaluation_notes=eval_notes,
        active_page="metrics"
    )


@app.route("/agents")
def agents():
    """Agent Activity Center: Execution logs and agent workflow status."""
    hardware = get_hardware_profile()
    experiments = get_all_experiments_data()
    return render_template(
        "agents.html",
        hardware=hardware,
        experiments=experiments,
        active_page="agents"
    )


@app.route("/reports")
def reports():
    """Reports Page: Comprehensive downloadable research reports."""
    experiments = get_all_experiments_data()
    datasets = get_all_datasets_data()
    return render_template("reports.html", experiments=experiments, datasets=datasets, active_page="reports")


@app.route("/reports/experiments/<id>.pdf")
def download_experiment_pdf(id: str):
    """Generates and serves downloadable publication PDF for an experiment."""
    exp_list = get_all_experiments_data()
    target_exp = next((e for e in exp_list if e["experiment_id"] == id), None)
    if not target_exp:
        abort(404, description=f"Experiment '{id}' not found.")

    dataset_name = target_exp["dataset_name"]
    pdf_path = generate_experiment_pdf(dataset_name, id)
    return send_file(pdf_path, as_attachment=True, download_name=f"AeroVision_Report_{dataset_name}_{id}.pdf")


@app.route("/artifacts/<path:subpath>")
def serve_artifact(subpath: str):
    """Safely serves saved model weights, metric CSVs, or charts from disk."""
    full_path = (PROJECT_ROOT / subpath).resolve()
    # Prevent directory traversal
    if not str(full_path).startswith(str(PROJECT_ROOT)):
        abort(403)
    if not full_path.exists():
        abort(404)
    return send_file(full_path)


# ==============================================================================
# REST API Endpoints for Charting & Interactive Clients
# ==============================================================================

@app.route("/api/experiments/<id>/history/<arch>")
def api_training_history(id: str, arch: str):
    """Returns training loss and accuracy history JSON for Chart.js."""
    exp_list = get_all_experiments_data()
    target = next((e for e in exp_list if e["experiment_id"] == id), None)
    if not target:
        return jsonify({"error": "Experiment not found"}), 404

    dataset_name = target["dataset_name"]
    hist_p = PROJECT_ROOT / "metrics" / dataset_name / id / arch / "training_history.csv"
    if not hist_p.exists():
        return jsonify({"error": "Training history not found"}), 404

    records = []
    with open(hist_p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            records.append({
                "epoch": int(r["epoch"]),
                "train_loss": float(r["train_loss"]),
                "val_loss": float(r["val_loss"]),
                "train_accuracy": float(r["train_accuracy"]) * 100,
                "val_accuracy": float(r["val_accuracy"]) * 100
            })
    return jsonify(records)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
