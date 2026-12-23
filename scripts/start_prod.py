"""Production startup entrypoint: fetch/verify Stage 05B bundles, validate config, migrate, launch 1 Uvicorn worker."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def _ensure_models_downloaded(root: Path) -> None:
    cm_dir = Path(os.environ.get("MODEL_DIR", str(root / "models")))
    ai_dir = Path(os.environ.get("MODEL_DIR_AI4I", str(root / "models_ai4i")))
    if (cm_dir / "freeze_manifest.json").is_file() and (ai_dir / "freeze_manifest.json").is_file():
        return

    url = os.environ.get("CPMS_MODELS_URL", "").strip()
    if not url:
        print("[FATAL] Model bundles missing and CPMS_MODELS_URL is not set.", file=sys.stderr)
        raise SystemExit(1)

    headers = {"Accept": "application/octet-stream", "User-Agent": "CPMS-Startup/1.0"}
    token = os.environ.get("CPMS_MODELS_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(req, timeout=60) as resp:
            while chunk := resp.read(65536):
                tmp.write(chunk)

    try:
        cm_dir.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsafe archive member type rejected: {member.name}")
                norm = Path(member.name)
                if norm.is_absolute() or ".." in norm.parts:
                    raise ValueError(f"Unsafe archive entry rejected: {member.name}")
                if not (norm.parts and norm.parts[0] in {"models", "models_ai4i"}):
                    raise ValueError(f"Unexpected archive path rejected: {member.name}")
            tf.extractall(path=cm_dir.parent)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    env_mode = os.environ.get("ENVIRONMENT", "development").strip().lower()
    raw_db = os.environ.get("DATABASE_URL", "")
    port = os.environ.get("PORT", "8000")
    print(f"[STARTUP] environment={env_mode} port={port} database_url_present={bool(raw_db.strip())}", flush=True)

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from sqlalchemy.engine import make_url
    from src.db.session import _resolve_database_url

    try:
        resolved_url = _resolve_database_url()
        parsed = make_url(resolved_url)
        sslmode = parsed.query.get("sslmode", "none")
        print(f"[STARTUP] database_url_parsed=ok driver={parsed.drivername} sslmode={sslmode}", flush=True)
    except Exception as exc:
        print(f"[FATAL] Database URL validation failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)

    print("[STARTUP] Verifying model bundles...", flush=True)
    _ensure_models_downloaded(root)
    subprocess.run([sys.executable, str(root / "scripts/verify_serving_bundle.py")], check=True)
    print("[STARTUP] Running Alembic migrations...", flush=True)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(root), check=True)
    print("[STARTUP] Migrations complete. Launching Uvicorn (1 worker)...", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.serving.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--workers",
        "1",
    ]
    if os.environ.get("CPMS_PROXY_HEADERS", "true").strip().lower() in {"1", "true", "yes"}:
        cmd.extend(["--proxy-headers", "--forwarded-allow-ips", os.environ.get("FORWARDED_ALLOW_IPS", "*")])

    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
