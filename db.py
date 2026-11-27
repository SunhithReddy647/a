"""
AeroVision AI - SQLite Database and Persistence Layer (Phase D)
Implements WAL-mode SQLite storage for datasets, experiments, model jobs,
metrics, artifacts, logs, and user contact enquiries (PRD §18).
"""

import os
import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
DB_DIR = PROJECT_ROOT / "storage"
DB_PATH = DB_DIR / "aerovision.db"


def get_db_connection() -> sqlite3.Connection:
    """Creates a connection to SQLite database configured with WAL mode."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Initializes schema for all required tables according to PRD §18."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS datasets (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        source TEXT,
        kind TEXT DEFAULT 'benchmark',
        path TEXT,
        status TEXT,
        report_json TEXT,
        created_at TEXT
    );

    CREATE TABLE IF NOT EXISTS experiments (
        id TEXT PRIMARY KEY,
        dataset_id TEXT,
        name TEXT,
        config_json TEXT,
        status TEXT,
        execution_mode TEXT,
        created_at TEXT,
        started_at TEXT,
        finished_at TEXT,
        FOREIGN KEY (dataset_id) REFERENCES datasets(id)
    );

    CREATE TABLE IF NOT EXISTS model_jobs (
        id TEXT PRIMARY KEY,
        experiment_id TEXT,
        architecture TEXT NOT NULL,
        status TEXT,
        effective_config_json TEXT,
        device TEXT,
        started_at TEXT,
        finished_at TEXT,
        error_message TEXT,
        FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    );

    CREATE TABLE IF NOT EXISTS stages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT,
        stage_name TEXT,
        status TEXT,
        output_json TEXT,
        error_message TEXT,
        started_at TEXT,
        finished_at TEXT,
        FOREIGN KEY (job_id) REFERENCES model_jobs(id)
    );

    CREATE TABLE IF NOT EXISTS artifacts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT,
        job_id TEXT,
        artifact_type TEXT,
        relative_path TEXT,
        checksum TEXT,
        verified INTEGER DEFAULT 0,
        created_at TEXT
    );

    CREATE TABLE IF NOT EXISTS metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT,
        split_name TEXT,
        metric_name TEXT,
        metric_value REAL,
        unit TEXT,
        created_at TEXT,
        FOREIGN KEY (job_id) REFERENCES model_jobs(id)
    );

    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id TEXT,
        job_id TEXT,
        timestamp TEXT,
        agent TEXT,
        level TEXT,
        message TEXT
    );

    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT,
        image_path TEXT,
        true_label TEXT,
        predicted_label TEXT,
        confidence REAL,
        top5_json TEXT,
        gradcam_path TEXT,
        created_at TEXT
    );

    CREATE TABLE IF NOT EXISTS enquiries (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT,
        subject TEXT,
        message TEXT,
        created_at TEXT
    );
    """)

    conn.commit()
    conn.close()


def sync_disk_artifacts_to_db():
    """
    Scans models/ and metrics/ directories and registers existing verified
    datasets, experiments, and model jobs into SQLite.
    Zero retraining is performed.
    """
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Sync Datasets from datasets/manifests/
    manifests_root = PROJECT_ROOT / "datasets" / "manifests"
    if manifests_root.exists():
        for d_dir in manifests_root.iterdir():
            if d_dir.is_dir():
                d_id = d_dir.name
                sum_p = d_dir / "dataset_summary.json"
                report_json = ""
                d_name = d_id.replace("_", " ").title()
                if sum_p.exists():
                    with open(sum_p, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        report_json = json.dumps(data)
                        d_name = data.get("dataset_name", d_name)

                cursor.execute("""
                    INSERT INTO datasets (id, name, source, kind, path, status, report_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        report_json = excluded.report_json,
                        status = excluded.status
                """, (
                    d_id,
                    d_name,
                    "Hugging Face / USGS Urban Imagery" if "merced" in d_id else "NWPU Benchmark",
                    "benchmark",
                    str(d_dir),
                    "verified",
                    report_json,
                    datetime.now().isoformat()
                ))

    # 2. Sync Models and Experiments from models/
    models_root = PROJECT_ROOT / "models"
    if models_root.exists():
        for d_dir in models_root.iterdir():
            if not d_dir.is_dir():
                continue
            dataset_id = d_dir.name

            for exp_dir in d_dir.iterdir():
                if not exp_dir.is_dir():
                    continue
                exp_id = exp_dir.name

                # Register experiment
                cursor.execute("""
                    INSERT INTO experiments (id, dataset_id, name, config_json, status, execution_mode, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET status = excluded.status
                """, (
                    exp_id,
                    dataset_id,
                    f"{dataset_id.replace('_', ' ').title()} Coordinated Experiment",
                    "{}",
                    "COMPLETED",
                    "sequential",
                    datetime.now().isoformat()
                ))

                # Register model jobs
                for arch_dir in exp_dir.iterdir():
                    if not arch_dir.is_dir():
                        continue
                    arch = arch_dir.name
                    job_id = f"{exp_id}_{arch}"
                    cfg_p = arch_dir / "model_config.json"
                    meta_p = arch_dir / "model_metadata.json"

                    cfg_str = "{}"
                    if cfg_p.exists():
                        with open(cfg_p, "r", encoding="utf-8") as f:
                            cfg_str = f.read()

                    device_val = "cuda:0"
                    if meta_p.exists():
                        try:
                            with open(meta_p, "r", encoding="utf-8") as f:
                                device_val = json.load(f).get("device", "cuda:0")
                        except Exception:
                            pass

                    cursor.execute("""
                        INSERT INTO model_jobs (id, experiment_id, architecture, status, effective_config_json, device, started_at, finished_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            status = excluded.status,
                            effective_config_json = excluded.effective_config_json
                    """, (
                        job_id,
                        exp_id,
                        arch,
                        "COMPLETED",
                        cfg_str,
                        device_val,
                        datetime.now().isoformat(),
                        datetime.now().isoformat()
                    ))

                    # Register Artifacts
                    best_m = arch_dir / "best_model.pth"
                    if best_m.exists():
                        cursor.execute("""
                            INSERT INTO artifacts (experiment_id, job_id, artifact_type, relative_path, verified, created_at)
                            VALUES (?, ?, ?, ?, 1, ?)
                        """, (
                            exp_id,
                            job_id,
                            "best_model_weights",
                            str(best_m.relative_to(PROJECT_ROOT).as_posix()),
                            datetime.now().isoformat()
                        ))

                    # Sync Metrics from metrics/
                    metrics_p = PROJECT_ROOT / "metrics" / dataset_id / exp_id / arch / "metrics_summary.json"
                    if metrics_p.exists():
                        with open(metrics_p, "r", encoding="utf-8") as f:
                            m_data = json.load(f)
                            for m_name, m_val in m_data.items():
                                if isinstance(m_val, (int, float)):
                                    cursor.execute("""
                                        INSERT INTO metrics (job_id, split_name, metric_name, metric_value, unit, created_at)
                                        VALUES (?, 'TEST', ?, ?, '', ?)
                                    """, (
                                        job_id,
                                        m_name,
                                        float(m_val),
                                        datetime.now().isoformat()
                                    ))

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db()
    sync_disk_artifacts_to_db()
    print("Database schema initialized and synced from disk artifacts.")

