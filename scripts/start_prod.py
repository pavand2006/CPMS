"""Production startup entrypoint: validate config, verify models, run migrations, launch Uvicorn."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    env_mode = os.environ.get("ENVIRONMENT", "development").strip().lower()
    db_url = os.environ.get("DATABASE_URL", "").strip()

    if env_mode == "production":
        if not db_url:
            print("[FATAL] DATABASE_URL must be set in production.", file=sys.stderr)
            raise SystemExit(1)
        if db_url.startswith("sqlite"):
            print("[FATAL] SQLite DATABASE_URL is not permitted when ENVIRONMENT=production.", file=sys.stderr)
            raise SystemExit(1)

    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/verify_serving_bundle.py")], check=True)
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(root), check=True)

    port = os.environ.get("PORT", "8000")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.serving.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
    ]
    if os.environ.get("CPMS_PROXY_HEADERS", "true").strip().lower() in {"1", "true", "yes"}:
        cmd.extend(["--proxy-headers", "--forwarded-allow-ips", os.environ.get("FORWARDED_ALLOW_IPS", "*")])

    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
