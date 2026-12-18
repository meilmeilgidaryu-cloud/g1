#!/usr/bin/env python3
"""Validate the non-measured calibration pack without inventing missing data."""
import csv
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWED = {"literature", "derived", "estimated"}

def fail(message):
    raise ValueError(message)

def read_csv(path, required):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            fail(f"{path}: missing CSV header")
        missing = sorted(set(required) - set(reader.fieldnames))
        if missing:
            fail(f"{path}: missing columns: {', '.join(missing)}")
        return list(reader)

def number(row, key, path, minimum=None, maximum=None, strict_min=False):
    raw = row.get(key, "")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        fail(f"{path}: {key} must be numeric, got {raw!r}")
    if not math.isfinite(value):
        fail(f"{path}: {key} must be finite")
    if minimum is not None and (value <= minimum if strict_min else value < minimum):
        fail(f"{path}: {key} is below its permitted range")
    if maximum is not None and value > maximum:
        fail(f"{path}: {key} is above its permitted range")
    return value

def provenance(row, path, index):
    value = (row.get("provenance") or "").strip().lower()
    if value == "measured":
        fail(f"{path}: row {index}: measured data is excluded in this project stage")
    if value not in ALLOWED:
        fail(f"{path}: row {index}: provenance must be one of {sorted(ALLOWED)}")
    for key in ("reference", "uncertainty"):
        if not (row.get(key) or "").strip():
            fail(f"{path}: row {index}: {key} is required for traceability")

def validate():
    manifest_path = ROOT / "calibration/metadata/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("measurement_data_included") is not False:
        fail("manifest must explicitly declare measurement_data_included=false")
    if set(manifest.get("allowed_provenance", [])) != ALLOWED:
        fail("manifest allowed_provenance does not match the non-measured policy")
    if manifest.get("excluded_provenance") != ["measured"]:
        fail("manifest must explicitly exclude measured provenance")

    modes_path = ROOT / "calibration/soundboard/modes_96.csv"
    mode_cols = ["mode_id", "frequency_hz", "damping_rate_per_s", "modal_mass_kg",
                 "mode_shape_source", "provenance", "reference", "uncertainty"]
    modes = read_csv(modes_path, mode_cols)
    if modes and len(modes) != 96:
        fail(f"{modes_path}: expected 96 rows when populated, got {len(modes)}")
    seen = set()
    for i, row in enumerate(modes, 2):
        mode = int(number(row, "mode_id", modes_path, 0, 95))
        if mode in seen:
            fail(f"{modes_path}: duplicate mode_id {mode}")
        seen.add(mode)
        number(row, "frequency_hz", modes_path, 0, strict_min=True)
        number(row, "damping_rate_per_s", modes_path, 0)
        number(row, "modal_mass_kg", modes_path, 0, strict_min=True)
        if not (row.get("mode_shape_source") or "").strip():
            fail(f"{modes_path}: row {i}: mode_shape_source is required")
        provenance(row, modes_path, i)
    if modes and seen != set(range(96)):
        fail(f"{modes_path}: mode IDs must cover 0..95")

    strings_path = ROOT / "calibration/strings/string_termination.csv"
    string_cols = ["string_lane", "midi_note", "course_index", "round_trip_delay_samples",
                   "characteristic_impedance_ns_per_m", "hammer_reflection", "bridge_reflection",
                   "intrinsic_decay_per_round_trip", "provenance", "reference", "uncertainty"]
    strings = read_csv(strings_path, string_cols)
    if strings and len(strings) != 768:
        fail(f"{strings_path}: expected 768 rows when populated, got {len(strings)}")
    lanes = set()
    for i, row in enumerate(strings, 2):
        lane = int(number(row, "string_lane", strings_path, 0, 767))
        if lane in lanes:
            fail(f"{strings_path}: duplicate string_lane {lane}")
        lanes.add(lane)
        number(row, "midi_note", strings_path, 21, 108)
        number(row, "course_index", strings_path, 0, 2)
        number(row, "round_trip_delay_samples", strings_path, 1, 4096)
        number(row, "characteristic_impedance_ns_per_m", strings_path, 0, strict_min=True)
        number(row, "hammer_reflection", strings_path, -1, 1)
        number(row, "bridge_reflection", strings_path, -1, 1)
        number(row, "intrinsic_decay_per_round_trip", strings_path, 0, 1)
        provenance(row, strings_path, i)
    if strings and lanes != set(range(768)):
        fail(f"{strings_path}: string lanes must cover 0..767")

    if not modes and not strings:
        print("Calibration schema valid; no calibration coefficients supplied (model remains uncalibrated).")
    else:
        print(f"Calibration schema valid; {len(modes)}/96 soundboard modes and "
              f"{len(strings)}/768 string lanes supplied.")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(validate())
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Calibration validation failed: {exc}", file=sys.stderr)
        sys.exit(1)
