"""Idempotent demonstration fleet initialization for local development.

Run explicitly to populate the database with 4 sample AI4I machines:
    python -m src.serving.demo_fleet
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sqlalchemy.orm import Session

from src.db import crud
from src.db.session import Base, SessionLocal, engine
from src.serving.main import (
    AI4IReading,
    _state,
    load_models_into_state,
    run_ai4i_inference_and_persist,
)

SAMPLE_FLEET: list[dict] = [
    {
        "machine_id": "M-1024",
        "air_temp_k": 304.5,
        "process_temp_k": 313.2,
        "rotational_speed_rpm": 1280.0,
        "torque_nm": 68.5,
        "tool_wear_min": 215.0,
        "type": "L",
    },
    {
        "machine_id": "M-1031",
        "air_temp_k": 300.2,
        "process_temp_k": 310.1,
        "rotational_speed_rpm": 1420.0,
        "torque_nm": 52.0,
        "tool_wear_min": 145.0,
        "type": "M",
    },
    {
        "machine_id": "M-1007",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551.0,
        "torque_nm": 42.8,
        "tool_wear_min": 12.0,
        "type": "H",
    },
    {
        "machine_id": "M-1042",
        "air_temp_k": 297.5,
        "process_temp_k": 307.8,
        "rotational_speed_rpm": 1605.0,
        "torque_nm": 38.2,
        "tool_wear_min": 25.0,
        "type": "L",
    },
]

SAMPLE_MACHINE_IDS: frozenset[str] = frozenset(m["machine_id"] for m in SAMPLE_FLEET)


def seed_demo_fleet(db: Session) -> dict[str, int]:
    """Idempotently seed the 4 demonstration machines if not already present.

    Requires AI4I models to be loaded in `_state`.
    Returns counts: {"created": int, "skipped": int}.
    """
    if not _state.get("ai4i_ready"):
        raise RuntimeError(
            "AI4I models are not loaded. Train models or set MODEL_DIR_AI4I before seeding."
        )

    created = 0
    skipped = 0
    for item in SAMPLE_FLEET:
        if crud.get_machine_by_id(db, item["machine_id"]) is not None:
            skipped += 1
            continue
        reading = AI4IReading(**item)
        run_ai4i_inference_and_persist(reading, db, is_sample=True)
        created += 1
    return {"created": created, "skipped": skipped}


def main() -> None:
    Base.metadata.create_all(bind=engine)
    load_models_into_state()
    db = SessionLocal()
    try:
        summary = seed_demo_fleet(db)
        print(
            f"Demo fleet initialization complete: "
            f"{summary['created']} created, {summary['skipped']} skipped."
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
