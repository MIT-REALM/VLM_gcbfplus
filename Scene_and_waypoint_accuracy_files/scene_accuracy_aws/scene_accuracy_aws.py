#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-file pipeline:
1) Call Anthropic models on AWS Bedrock to extract scene JSON from images.
2) Save one Excel per model with Agent/Goal/Obstacle vertices.
3) Compare each per-model Excel with environment_log.xlsx → results_accuracy.xlsx.

Models + AWS profiles
---------------------
Profile 1 (MyProfile1):
  "opus_4.1"   -> us.anthropic.claude-opus-4-1-20250805-v1:0
  "sonnet_3.5" -> anthropic.claude-3-5-sonnet-20240620-v1:0
  "haiku_3"    -> anthropic.claude-3-haiku-20240307-v1:0

Profile 2 (MyProfile2):
  "opus_3"     -> us.anthropic.claude-3-opus-20240229-v1:0
  "sonnet_3"   -> anthropic.claude-3-sonnet-20240229-v1:0
"""

"""
Command to execute:  python scene_accuracy_aws.py --img-dir new_minor_grid_off --threads 5
"""

import os
import re
import ast
import math
import json
import time
import random
import base64
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, ProfileNotFound

import pandas as pd
import numpy as np
import argparse

# ============================== CONFIG ==============================
# Default image folder
DEFAULT_IMG_DIR = "../new_minor_grid_off"
# Output accuracy workbook
ACCURACY_OUT = "results_accuracy.xlsx"
# Master file name (accept either of the common names; we’ll auto-pick what exists)
MASTER_FILES_CANDIDATES = ["../new_minor_grid_off/environment_log.xlsx",
                           "../new_minor_grid_off/environments_log.xlsx"]

# Tolerance for comparison (agent/goal/obstacles)
TOL = 0.5

# Models and their Bedrock IDs + which AWS profile to use
MODEL_TO_ARN = {
    # Profile 1
    "opus_4.1":   "us.anthropic.claude-opus-4-1-20250805-v1:0",
    "sonnet_3.5": "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "haiku_3":    "anthropic.claude-3-haiku-20240307-v1:0",
    # Profile 2
    "opus_3":     "us.anthropic.claude-3-opus-20240229-v1:0",
    "sonnet_3":   "anthropic.claude-3-sonnet-20240229-v1:0",
}

MODEL_TO_PROFILE = {
    "opus_4.1":   "MyProfile1",
    "sonnet_3.5": "MyProfile1",
    "haiku_3":    "MyProfile1",
    "opus_3":     "MyProfile2",
    "sonnet_3":   "MyProfile2",
}

DEFAULT_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

# ========================= Bedrock client cache ======================
_client_cache: Dict[Tuple[str, str], Any] = {}  # (profile, region) -> bedrock-runtime client


def _get_bedrock_client(profile: str, region: str = DEFAULT_REGION):
    key = (profile, region)
    if key in _client_cache:
        return _client_cache[key]
    try:
        session = boto3.Session(profile_name=profile, region_name=region)
        cfg = Config(
            retries={"max_attempts": 10, "mode": "standard"},
            read_timeout=120,
            connect_timeout=30,
        )
        cli = session.client("bedrock-runtime", region_name=region, config=cfg)
        _client_cache[key] = cli
        return cli
    except ProfileNotFound as e:
        raise RuntimeError(
            f"AWS profile '{profile}' not found. Configure it with: aws configure --profile {profile}"
        ) from e
    except NoCredentialsError as e:
        raise RuntimeError(f"Unable to locate AWS credentials for profile '{profile}'.") from e


# ============================== IO helpers ===========================
def _encode_image_b64(image_path: str) -> Tuple[str, str]:
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    ext = p.suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        raise ValueError("Image must be .png or .jpg/.jpeg")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return base64.b64encode(p.read_bytes()).decode("utf-8"), mime


# ============================== Prompt ===============================
def _strict_schema() -> str:
    return """
SELF-AUDIT (SILENT)
• Verify every coordinate is within [0,10] and lies in S = {0.0,0.5,…,10.0}.
• Rectangles: exactly 2 unique x’s and 2 unique y’s; snap inward if needed.
• Edges alternate horizontal/vertical; no diagonals.
• First vertex is bottom-left; list vertices CCW; do not repeat last=first.
• Reject boundaries that include white pixels; shrink inward if needed.

FINAL OUTPUT
Return ONLY this JSON between markers:

###OUTPUT_START###
{
  "agent": [x, y],
  "goal": [x, y],
  "obstacles": [
    {"id": "obs_1", "vertices": [[x1,y1],[x2,y2],...]},
    {"id": "obs_2", "vertices": [[x1,y1],[x2,y2],...]}
  ]
}
###OUTPUT_END###
""".strip()


def _make_prompt() -> str:
    return f"""
You will see an image of a 2D 10×10 world on a white background.
- Obstacles are SOLID BLACK rectilinear shapes (axis-aligned edges only).
- Agent is a BLUE dot; goal is a GREEN star. Gridlines at integer coords.
- Origin (0,0) bottom-left; y increases upward.

Rules
- Coordinates must be from S = [0.0, 0.5, ..., 10.0].
- Start obstacle vertices at the BOTTOM-LEFT corner. Order CCW.
- Do not merge separate black regions if a white gap ≥ 0.4 exists.
- If an edge lies between gridlines, SNAP INWARD to nearest value in S.

{_strict_schema()}
""".strip()


def _extract_json_from_text(text: str) -> dict:
    if "###OUTPUT_START###" in text and "###OUTPUT_END###" in text:
        text = text.split("###OUTPUT_START###", 1)[1].split("###OUTPUT_END###", 1)[0].strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model response.")
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Unclosed JSON object in model response.")


# =================== Geometry + normalization ========================
def _snap05(x: float) -> float:
    return round(float(x) * 2.0) / 2.0


def _signed_area(vertices: List[List[float]]) -> float:
    area = 0.0
    n = len(vertices)
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _rotate_to_start(vertices: List[List[float]], start_idx: int) -> List[List[float]]:
    return vertices[start_idx:] + vertices[:start_idx]


def _bottom_left_index(vertices: List[List[float]]) -> int:
    return min(range(len(vertices)), key=lambda i: (vertices[i][1], vertices[i][0]))


def _ensure_ccw_and_bottom_left(vertices: List[List[float]]) -> List[List[float]]:
    if len(vertices) < 3:
        return vertices[:]
    if vertices[0] == vertices[-1]:
        vertices = vertices[:-1]
    bl = _bottom_left_index(vertices)
    v = _rotate_to_start(vertices, bl)
    if _signed_area(v) < 0:
        v = [v[0]] + list(reversed(v[1:]))
    return v


def _validate_and_normalize_scene(scene: dict) -> dict:
    if not isinstance(scene, dict):
        raise ValueError("Scene must be a JSON object.")
    for k in ("agent", "goal", "obstacles"):
        if k not in scene:
            raise ValueError(f"Missing key: {k}")

    def _xy(v):
        return isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)

    if not _xy(scene["agent"]) or not _xy(scene["goal"]):
        raise ValueError("agent/goal must be [x,y] numbers.")

    ax, ay = _snap05(scene["agent"][0]), _snap05(scene["agent"][1])
    gx, gy = _snap05(scene["goal"][0]), _snap05(scene["goal"][1])
    for name, (x, y) in (("agent", (ax, ay)), ("goal", (gx, gy))):
        if not (0.0 <= x <= 10.0 and 0.0 <= y <= 10.0):
            raise ValueError(f"{name} out of bounds: {[x, y]}")

    obstacles = scene["obstacles"]
    if not isinstance(obstacles, list):
        raise ValueError("obstacles must be a list.")

    norm_obs = []
    for i, ob in enumerate(obstacles, start=1):
        if not isinstance(ob, dict):
            raise ValueError(f"obstacle #{i} must be an object.")
        oid = ob.get("id", f"obs_{i}")
        verts = ob.get("vertices")
        if not (isinstance(verts, list) and len(verts) >= 3):
            raise ValueError(f"{oid} must have >=3 vertices.")

        snapped = []
        for v in verts:
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                raise ValueError(f"{oid} has a non-[x,y] vertex: {v}")
            x, y = _snap05(v[0]), _snap05(v[1])
            if not (0.0 <= x <= 10.0 and 0.0 <= y <= 10.0):
                raise ValueError(f"{oid} vertex out of bounds: {[x, y]}")
            snapped.append([x, y])

        snapped = _ensure_ccw_and_bottom_left(snapped)
        norm_obs.append({"id": str(oid), "vertices": snapped})

    return {"agent": [ax, ay], "goal": [gx, gy], "obstacles": norm_obs}


# =================== Bedrock call with backoff =======================
def _call_bedrock(image_path: str, model_key: str, region: str = DEFAULT_REGION) -> dict:
    if model_key not in MODEL_TO_ARN:
        raise ValueError(f"Unknown model '{model_key}'. Choose from {list(MODEL_TO_ARN.keys())}")
    model_id = MODEL_TO_ARN[model_key]
    profile = MODEL_TO_PROFILE[model_key]
    client = _get_bedrock_client(profile, region)

    b64, mime = _encode_image_b64(image_path)
    prompt = _make_prompt()

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 800,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
            ]}
        ]
    }

    last_err = None
    for attempt in range(10):
        try:
            resp = client.invoke_model(
                modelId=model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            payload = json.loads(resp["body"].read())
            text = payload["content"][0]["text"]
            raw = _extract_json_from_text(text)
            return _validate_and_normalize_scene(raw)
        except ClientError as e:
            code = getattr(e, "response", {}).get("Error", {}).get("Code")
            if code == "ThrottlingException" and attempt < 9:
                sleep = (0.5 * (2 ** attempt)) + random.uniform(0, 0.4)
                time.sleep(min(sleep, 8.0))
                last_err = e
                continue
            last_err = e
            break
        except (BotoCoreError, KeyError, json.JSONDecodeError, IndexError, ValueError) as e:
            last_err = e
            break

    raise RuntimeError(f"Bedrock error: {last_err}")


# ========================= Public API ================================
def extract_scene_from_image(image_path: str, model: str, region: str = DEFAULT_REGION) -> dict:
    return _call_bedrock(image_path, model_key=model, region=region)


# ========================= Batch runner (from main.py) ===============
def _fmt_xy(xy): return f"({float(xy[0]):.2f},{float(xy[1]):.2f})"
def _fmt_vertices(verts): return "[" + ", ".join(_fmt_xy(v) for v in verts) + "]"


def _write_excel(rows: List[Dict], out_path: Path):
    max_obs = 0
    for r in rows:
        for k in r.keys():
            if k.startswith("Obstacle"):
                try:
                    idx = int(k.replace("Obstacle", ""))
                    max_obs = max(max_obs, idx)
                except Exception:
                    pass
    cols = ["Image", "Model", "Agent", "Goal"] + [f"Obstacle{i}" for i in range(1, max_obs + 1)]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    df = df[cols]
    df.to_excel(out_path, index=False)


def _call_one(model_name: str, img: Path, region: str) -> Tuple[str, Dict]:
    scene = extract_scene_from_image(str(img), model=model_name, region=region)
    row = {"Image": img.name, "Model": model_name,
           "Agent": _fmt_xy(scene["agent"]), "Goal": _fmt_xy(scene["goal"])}
    for i, ob in enumerate(scene.get("obstacles", []), start=1):
        row[f"Obstacle{i}"] = _fmt_vertices(ob["vertices"])
    return model_name, row


def run_batch(img_dir: Path, models: List[str], threads: int, region: str) -> List[Path]:
    if not img_dir.exists():
        raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")
    images = sorted(img_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No PNG images in {img_dir.resolve()}")

    per_model_rows: Dict[str, List[Dict]] = {name: [] for name in models}
    for img in images:
        print(f"\n=== {img.name} ===")
        with ThreadPoolExecutor(max_workers=min(threads, len(models))) as pool:
            futures = {pool.submit(_call_one, name, img, region): name for name in models}
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    _, row = fut.result()
                    per_model_rows[name].append(row)
                    print(f"[OK] {name}")
                except Exception as e:
                    per_model_rows[name].append(
                        {"Image": img.name, "Model": name, "Agent": "ERR", "Goal": f"ERR: {e}"}
                    )
                    print(f"[ERR] {name} -> {e}")

    # Write one Excel per model; name includes profile for clarity
    out_paths: List[Path] = []
    for name in models:
        profile = MODEL_TO_PROFILE[name]
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        out_path = Path.cwd() / f"Model_result_sheets/results_{safe_name}_({profile}).xlsx"
        out_path.parent.mkdir(parents=True, exist_ok=True)  # NEW
        _write_excel(per_model_rows[name], out_path)
        out_paths.append(out_path)
        print(f"[OK] Wrote: {out_path.name}")
    return out_paths


# ====================== Compare (merged compare_results.py) ==========
MASTER_AGENT_COL = "agent  position"   # note: matches your sheet header
MASTER_GOAL_COL  = "goal position"
MASTER_OBS_COLS  = [f"obstacle{i}" for i in range(1, 7)]

CHILD_IMAGE_COL = "image"
CHILD_MODEL_COL = "model"
CHILD_AGENT_COL = "agent"
CHILD_GOAL_COL  = "goal"
CHILD_OBS_COLS  = [f"obstacle{i}" for i in range(1, 7)]


def _safe_literal_eval(s: Any):
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return None
    if isinstance(s, (list, tuple, dict)):
        return s
    if isinstance(s, str):
        txt = s.strip()
        if txt == "" or txt.lower() in {"none", "nan"}:
            return None
        try:
            return ast.literal_eval(txt)
        except Exception:
            if txt.startswith("(") and txt.endswith(")"):
                try:
                    return ast.literal_eval(f"[{txt}]")
                except Exception:
                    return None
            return None
    return None


def _to_point_list(value: Any) -> List[Tuple[float, float]]:
    parsed = _safe_literal_eval(value)
    if parsed is None:
        return []

    def _as_xy(p):
        if isinstance(p, (list, tuple)) and len(p) == 2:
            try:
                return (float(p[0]), float(p[1]))
            except Exception:
                return None
        return None

    pts: List[Tuple[float, float]] = []
    if isinstance(parsed, (list, tuple)):
        if len(parsed) == 2 and all(isinstance(c, (int, float)) for c in parsed):
            xy = _as_xy(parsed)
            if xy:
                pts.append(xy)
        else:
            for item in parsed:
                xy = _as_xy(item)
                if xy:
                    pts.append(xy)
    return pts


def _to_single_point(value: Any) -> Optional[Tuple[float, float]]:
    pts = _to_point_list(value)
    if len(pts) == 1:
        return pts[0]
    return None


def _within_tol(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _point_match(p: Tuple[float, float], q: Tuple[float, float], tol: float) -> bool:
    return _within_tol(p[0], q[0], tol) and _within_tol(p[1], q[1], tol)


def _point_list_match_unordered(A: List[Tuple[float, float]],
                                B: List[Tuple[float, float]],
                                tol: float) -> bool:
    if len(A) != len(B):
        return False
    if not A and not B:
        return True

    used = [False] * len(B)
    for p in A:
        best_j = -1
        best_dist = float("inf")
        for j, q in enumerate(B):
            if used[j]:
                continue
            if not _point_match(p, q, tol):
                continue
            d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
            if d < best_dist:
                best_dist = d
                best_j = j
        if best_j >= 0:
            used[best_j] = True
        else:
            return False
    return True


def compare_agent_goal(master_val, child_val, tol: float) -> bool:
    mp = _to_single_point(master_val)
    cp = _to_single_point(child_val)
    if mp is None or cp is None:
        return False
    return _point_match(mp, cp, tol)


def compare_obstacle(master_val, child_val, tol: float) -> bool:
    mpts = _to_point_list(master_val)
    cpts = _to_point_list(child_val)
    return _point_list_match_unordered(mpts, cpts, tol)


def resolve_columns(df: pd.DataFrame, targets: List[str]) -> Dict[str, str]:
    def norm(s: str) -> str:
        return "".join(str(s).strip().lower().split())
    actuals = {norm(c): c for c in df.columns}
    out = {}
    for t in targets:
        key = norm(t)
        if key in actuals:
            out[t] = actuals[key]
    return out


def score_child_against_master(master_df: pd.DataFrame, child_df: pd.DataFrame, tol: float) -> (pd.DataFrame, float):
    m_cols = resolve_columns(master_df, [MASTER_AGENT_COL, MASTER_GOAL_COL] + MASTER_OBS_COLS)
    c_cols = resolve_columns(child_df, [CHILD_IMAGE_COL, CHILD_MODEL_COL, CHILD_AGENT_COL, CHILD_GOAL_COL] + CHILD_OBS_COLS)

    m_agent = m_cols.get(MASTER_AGENT_COL)
    m_goal  = m_cols.get(MASTER_GOAL_COL)
    if not m_agent or not m_goal:
        raise ValueError("Master Agent/Goal columns not found. Found: " + ", ".join(master_df.columns))

    c_agent = c_cols.get(CHILD_AGENT_COL)
    c_goal  = c_cols.get(CHILD_GOAL_COL)
    if not c_agent or not c_goal:
        raise ValueError("Child Agent/Goal columns not found. Found: " + ", ".join(child_df.columns))

    m_obs_cols = [m_cols.get(col) for col in MASTER_OBS_COLS if m_cols.get(col)]
    c_obs_cols = [c_cols.get(col) for col in CHILD_OBS_COLS if c_cols.get(col)]

    rows = []
    total_correct_all = 0
    total_items_all = 0

    n = min(len(master_df), len(child_df))
    for idx in range(n):
        m_row = master_df.iloc[idx]
        c_row = child_df.iloc[idx]

        correct = 0
        total_items = 0

        agent_ok = compare_agent_goal(m_row[m_agent], c_row[c_agent], tol)
        correct += 1 if agent_ok else 0
        total_items += 1

        goal_ok = compare_agent_goal(m_row[m_goal], c_row[c_goal], tol)
        correct += 1 if goal_ok else 0
        total_items += 1

        master_obs_vals = []
        for col in m_obs_cols:
            pts = _to_point_list(m_row[col]) if col in m_row else []
            if len(pts) > 0:
                master_obs_vals.append(m_row[col])

        child_obs_vals = []
        for col in c_obs_cols:
            pts = _to_point_list(c_row[col]) if col in c_row else []
            child_obs_vals.append(c_row[col] if len(pts) > 0 else None)

        total_items += len(master_obs_vals)
        child_used = [False] * len(child_obs_vals)
        obs_matches = 0

        for m_val in master_obs_vals:
            matched = False
            for j, c_val in enumerate(child_obs_vals):
                if child_used[j] or c_val is None:
                    continue
                if compare_obstacle(m_val, c_val, tol):
                    child_used[j] = True
                    matched = True
                    break
            if matched:
                obs_matches += 1

        correct += obs_matches

        total_correct_all += correct
        total_items_all += total_items

        rows.append({
            "Row": idx + 1,
            "Agent_Correct": int(agent_ok),
            "Goal_Correct": int(goal_ok),
            "Master_Obstacle_Count": len(master_obs_vals),
            "Matched_Obstacles": obs_matches,
            "Row_Accuracy": (correct / total_items) if total_items > 0 else np.nan,
        })

    details_df = pd.DataFrame(rows)
    overall_acc = (total_correct_all / total_items_all) if total_items_all > 0 else float("nan")
    return details_df, overall_acc


def run_comparison(result_files: List[Path], master_candidates: List[str], out_file: Path):
    master_path = None
    for name in master_candidates:
        p = Path(name)
        if p.exists():
            master_path = p
            break
    if master_path is None:
        raise FileNotFoundError(f"Master file not found. Looked for: {master_candidates}")

    master_df = pd.read_excel(master_path)

    with pd.ExcelWriter(out_file, engine="xlsxwriter") as writer:
        summary_rows = []
        for child_path in result_files:
            if not child_path.exists():
                print(f"WARNING: skipping missing file {child_path}")
                continue
            child_df = pd.read_excel(child_path)
            details_df, overall_acc = score_child_against_master(master_df, child_df, TOL)
            sheet_name = child_path.stem[:31]
            details_df.to_excel(writer, sheet_name=sheet_name, index=False)
            summary_rows.append({"Child_File": child_path.name,
                                 "Accuracy_%": round(100.0 * overall_acc, 2) if not math.isnan(overall_acc) else np.nan})
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="summary", index=False)
    print(f"[OK] Wrote accuracy workbook: {out_file.name}")


# ============================== CLI =================================
def parse_args():
    ap = argparse.ArgumentParser(description="Run Bedrock scene extraction + comparison in one script.")
    ap.add_argument("--img-dir", type=str, default=DEFAULT_IMG_DIR, help="Folder with .png images")
    ap.add_argument("--models", type=str, nargs="*", default=list(MODEL_TO_ARN.keys()),
                    help=f"Models to run. Choices: {list(MODEL_TO_ARN.keys())}")
    ap.add_argument("--threads", type=int, default=5, help="Max parallel model calls per image")
    ap.add_argument("--region", type=str, default=DEFAULT_REGION, help="AWS region (default from env/us-east-1)")
    ap.add_argument("--skip-compare", action="store_true", help="Only run inference, skip comparison")
    return ap.parse_args()


def main():
    args = parse_args()
    img_dir = Path(args.img_dir)
    models = [m for m in args.models if m in MODEL_TO_ARN]
    if not models:
        raise ValueError("No valid models selected.")

    start_time = time.perf_counter()
    print(f"Running on {img_dir.resolve()} with models: {models}")
    result_files = run_batch(img_dir, models, args.threads, args.region)

    if not args.skip_compare:
        run_comparison(result_files, MASTER_FILES_CANDIDATES, Path.cwd() / ACCURACY_OUT)

    elapsed = (time.perf_counter() - start_time) / 60
    print(f"\nTotal execution time: {elapsed:.2f} minutes")


if __name__ == "__main__":
    main()
