import os
import io
import unittest
from pathlib import Path
from PIL import Image

from app import app
from db import get_db_connection

class TestWebApp(unittest.TestCase):
    """Automated integration tests for AeroVision AI Flask web application."""

    def setUp(self):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        self.client = app.test_client()

    def test_home_page(self):
        """Verify GET / renders home.html with platform overview and real results."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("AeroVision", html)
        self.assertIn("Intelligent Aerial Image Classification", html)
        self.assertIn("Explore Research", html)
        self.assertIn("Start Classification", html)

    def test_about_page(self):
        """Verify GET /about renders about.html with architectures and datasets."""
        response = self.client.get("/about")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("ResNet50", html)
        self.assertIn("VGG16", html)
        self.assertIn("EfficientNet-B0", html)
        self.assertIn("UC Merced", html)
        self.assertIn("NWPU-RESISC45", html)

    def test_contact_page_get_and_post(self):
        """Verify GET /contact and enquiry form submission POST /contact."""
        response = self.client.get("/contact")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Submit Research Enquiry", response.data.decode("utf-8"))

        post_data = {
            "name": "Prof. Test Researcher",
            "email": "test@research.edu",
            "subject": "Benchmark Verification Enquiry",
            "message": "Automated integration test submission verifying database persistence."
        }
        post_response = self.client.post("/contact", data=post_data, follow_redirects=True)
        self.assertEqual(post_response.status_code, 200)
        self.assertIn("submitted successfully", post_response.data.decode("utf-8"))

        # Verify record exists in SQLite
        conn = get_db_connection()
        row = conn.execute("SELECT * FROM enquiries WHERE email = ?", ("test@research.edu",)).fetchone()
        conn.close()
        self.assertIsNotNone(row)
        self.assertEqual(row["name"], "Prof. Test Researcher")

    def test_dashboard_page(self):
        """Verify GET /dashboard renders dashboard.html with KPIs and hardware stats."""
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Application Intelligence Dashboard", html)
        self.assertIn("Compute Hardware", html)
        self.assertIn("Recent Experiment Benchmarks", html)

    def test_datasets_pages(self):
        """Verify GET /datasets and /datasets/<id> render correctly."""
        response = self.client.get("/datasets")
        self.assertEqual(response.status_code, 200)
        self.assertIn("UC Merced", response.data.decode("utf-8"))

        detail_response = self.client.get("/datasets/uc_merced")
        self.assertEqual(detail_response.status_code, 200)
        detail_html = detail_response.data.decode("utf-8")
        self.assertIn("21", detail_html)
        self.assertIn("agricultural", detail_html)

    def test_experiments_pages(self):
        """Verify GET /experiments and /experiments/<id> render correctly."""
        response = self.client.get("/experiments")
        self.assertEqual(response.status_code, 200)
        self.assertIn("EXP_20261107_234810", response.data.decode("utf-8"))

        detail_response = self.client.get("/experiments/EXP_20261107_234810")
        self.assertEqual(detail_response.status_code, 200)
        detail_html = detail_response.data.decode("utf-8")
        self.assertIn("ResNet50", detail_html)
        self.assertIn("VGG16", detail_html)
        self.assertIn("EfficientNet-B0", detail_html)
        self.assertIn("Three-Architecture Comparative Benchmark", detail_html)

    def test_model_library_page(self):
        """Verify GET /models renders model_library.html with trained checkpoints."""
        response = self.client.get("/models")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Model Weights", html)
        self.assertIn("best_model.pth", html)

    def test_metrics_explorer_page(self):
        """Verify GET /metrics renders metrics.html."""
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Metrics", html)
        self.assertIn("Full Classification Report", html)

    def test_agents_page(self):
        """Verify GET /agents renders agents.html with the 6 deterministic ML agents."""
        response = self.client.get("/agents")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Workflow Agent Activity Center", html)
        self.assertIn("Dataset Intelligence Agent", html)
        self.assertIn("Preprocessing & Splitting Agent", html)

    def test_reports_page(self):
        """Verify GET /reports renders reports.html with download links."""
        response = self.client.get("/reports")
        self.assertEqual(response.status_code, 200)
        html = response.data.decode("utf-8")
        self.assertIn("Publications &amp; Artifact Reports", html)
        self.assertIn("Download Research PDF", html)

    def test_experiment_pdf_download(self):
        """Verify GET /reports/experiments/<id>.pdf downloads publication-grade PDF."""
        response = self.client.get("/reports/experiments/EXP_20261107_234810.pdf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content_type, "application/pdf")
        self.assertTrue(response.data.startswith(b"%PDF-"))

    def test_artifacts_serving(self):
        """Verify GET /artifacts/<subpath> serves files from disk."""
        response = self.client.get("/artifacts/metrics/uc_merced/EXP_20261107_234810/comparison/all_models_comparison.csv")
        self.assertEqual(response.status_code, 200)
        csv_text = response.data.decode("utf-8")
        self.assertIn("ResNet50", csv_text)
        self.assertIn("Accuracy", csv_text)

    def test_api_history(self):
        """Verify GET /api/experiments/<id>/history/<arch> returns training history JSON."""
        response = self.client.get("/api/experiments/EXP_20261107_234810/history/ResNet50")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 20)
        self.assertIn("train_accuracy", data[0])

    def test_classify_get_and_post(self):
        """Verify GET /classify and POST /classify single image prediction with Grad-CAM."""
        get_res = self.client.get("/classify")
        self.assertEqual(get_res.status_code, 200)

        # Create a sample test image in memory
        img = Image.new("RGB", (256, 256), color=(73, 109, 137))
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format="JPEG")
        img_byte_arr.seek(0)

        data = {
            "dataset": "uc_merced",
            "experiment_id": "EXP_20261107_234810",
            "architecture": "ResNet50",
            "image": (img_byte_arr, "test_aerial_sample.jpg")
        }

        post_res = self.client.post("/classify", data=data, content_type="multipart/form-data")
        self.assertEqual(post_res.status_code, 200)
        html = post_res.data.decode("utf-8")
        self.assertIn("Classification Result", html)
        self.assertIn("Grad-CAM Explainability Overlay", html)
        self.assertIn("Confidence Score", html)
        self.assertIn("Spatial Saliency Diagnostics", html)
        self.assertIn("UAV Operational Guidance", html)

if __name__ == "__main__":
    unittest.main()
