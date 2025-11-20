#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
All-in-one GPT pipeline:
1) Call OpenAI (GPT-5, GPT-4o, GPT-4o-mini, GPT-4-Turbo-2024-04-09) to extract scene JSON from images.
   - GPT-5 reasoning effort selectable: --effort {low,medium} (default: medium).
2) Save one Excel per model with Agent/Goal/Obstacles.
3) Compare each Excel against environment_log.xlsx/environments_log.xlsx -> results_accuracy.xlsx.
"""
"""
python scene_accuracy_gpt.py --img-dir new_minor_grid_off --effort low --threads 5
# or default (medium reasoning for GPT-5):
python scene_accuracy_gpt.py --img-dir new_minor_grid_off --threads 5
"""

import os
import re
import ast
import math
import json
import base64
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
from openai import OpenAI

# ----------------------------- CLI -----------------------------
import argparse
def _parse_args():
    ap = argparse.ArgumentParser(description="GPT scene extraction + comparison (one file).")
    ap.add_argument("--img-dir", type=str, default="new_minor_grid_off", help="Folder with .png images")
    ap.add_argument("--threads", type=int, default=5, help="Max parallel images")
    ap.add_argument("--effort", type=str, choices=["low","medium"], default="medium",
                    help="GPT-5 reasoning effort")
    # You can override models if needed
    ap.add_argument(
        "--models",
        nargs="*",
        default=["gpt-5","gpt-4o","gpt-4o-mini","gpt-4-turbo-2024-04-09"],
        help="Models to run from: gpt-5, gpt-4o, gpt-4o-mini, gpt-4-turbo-2024-04-09"
    )
    return ap.parse_args()

# ---------------------- OpenAI client --------------------------
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set.")
client = OpenAI(api_key=api_key)

# ---------------------- IO helpers -----------------------------
def _encode_image_b64(image_path: str) -> Tuple[str, str]:
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    ext = p.suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        raise ValueError("Image must be .png or .jpg/.jpeg")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return base64.b64encode(p.read_bytes()).decode("utf-8"), mime

# -------------------- Prompt / schema ---------------------------
def _strict_schema() -> str:
    return """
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
- Obstacles are SOLID BLACK, axis-aligned rectangles or rectilinear polygons (horizontal/vertical edges only).
- The agent is a BLUE dot; the goal is a GREEN star. Major gridlines are at integer coordinates.
- Origin (0,0) is bottom-left; y increases upward.

Return ONLY the final JSON with agent, goal, and obstacle vertices.
- Vertices must start at the BOTTOM-LEFT corner and proceed COUNTER-CLOCKWISE (CCW).
- All coordinates must be within [0,10] and chosen from {0.0,0.5,1.0,...,9.5,10.0}.
- Never extend vertices beyond the visible black region.
- Do not include commentary, only the JSON between markers.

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
                return json.loads(text[start:i+1])
    raise ValueError("Unclosed JSON object in model response.")

# ---------------- Geometry + normalization ----------------------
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
    gx, gy = _snap05(scene["goal"][0]),  _snap05(scene["goal"][1])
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

# -------------------- OpenAI calls (multi-model) -------------------
_VALID_MODELS = {"gpt-5","gpt-4o","gpt-4o-mini","gpt-4-turbo-2024-04-09"}

def _call_openai(image_path: str, model: str, gpt5_effort: str) -> dict:
    b64, mime = _encode_image_b64(image_path)
    prompt = _make_prompt()
    try:
        if model == "gpt-5":
            # Responses API (no temperature/max_tokens here)
            r = client.responses.create(
                model="gpt-5",
                reasoning={"effort": gpt5_effort},
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"}
                    ]
                }],
            )
            text = r.output_text
        else:
            # Chat Completions for 4o / 4o-mini / 4-turbo-2024-04-09
            r = client.chat.completions.create(
                model=model,
                messages=[{"role":"user","content":[
                    {"type":"text","text":prompt},
                    {"type":"image_url","image_url":{"url":f"data:{mime};base64,{b64}"}}
                ]}],
                max_tokens=800,
                temperature=0.0,
            )
            text = r.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"OpenAI API error: {e}")

    raw = _extract_json_from_text(text)
    return _validate_and_normalize_scene(raw)

def extract_scene_from_image(image_path: str, model: str, gpt5_effort: str) -> dict:
    if model not in _VALID_MODELS:
        raise ValueError(f"model must be one of: {sorted(_VALID_MODELS)}")
    return _call_openai(image_path, model=model, gpt5_effort=gpt5_effort)

# ------------------- Excel helpers (from main) ------------------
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, index=False)

# ----------------------- Batch runner ---------------------------
def _run_one(img: Path, model: str, gpt5_effort: str) -> Dict:
    scene = extract_scene_from_image(str(img), model=model, gpt5_effort=gpt5_effort)
    row = {"Image": img.name, "Model": model,
           "Agent": _fmt_xy(scene["agent"]), "Goal": _fmt_xy(scene["goal"])}
    for i, ob in enumerate(scene.get("obstacles", []), start=1):
        row[f"Obstacle{i}"] = _fmt_vertices(ob["vertices"])
    return row

def run_batch(img_dir: Path, models: List[str], threads: int, gpt5_effort: str) -> List[Path]:
    if not img_dir.exists():
        raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")
    images = sorted(img_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No PNG images in {img_dir.resolve()}")

    out_files: List[Path] = []
    for model in models:
        print(f"\n[{model}] processing {len(images)} images with concurrency={threads}")
        rows: List[Dict] = []
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = {pool.submit(_run_one, img, model, gpt5_effort): img for img in images}
            for fut in as_completed(futures):
                img = futures[fut]
                try:
                    row = fut.result()
                    rows.append(row)
                    print(f"[OK] {img.name}")
                except Exception as e:
                    rows.append({"Image": img.name, "Model": model, "Agent": "ERR", "Goal": f"ERR: {e}"})
                    print(f"[ERR] {img.name} -> {e}")
        elapsed = (time.perf_counter() - t0) / 60.0
        print(f"[{model}] time: {elapsed:.2f} min")
        safe = re.sub(r"[^A-Za-z0-9_.-]+","_", model)

        out_path = Path.cwd() / f"Model_result_sheets/results_{safe}.xlsx"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_excel(rows, out_path)

        print("[OK] Wrote:", out_path.name)
        out_files.append(out_path)
    return out_files

# --------------- Comparison (merged compare) --------------------

PARENT = Path.cwd().parent

MASTER_FILES_CANDIDATES = [
    PARENT / "new_minor_grid_off" / "environment_log.xlsx",
    PARENT / "new_minor_grid_off" / "environments_log.xlsx",
]
TOL = 0.5  # tolerance

MASTER_AGENT_COL = "agent  position"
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
        raise ValueError("Master Agent/Goal columns not found.")

    c_agent = c_cols.get(CHILD_AGENT_COL)
    c_goal  = c_cols.get(CHILD_GOAL_COL)
    if not c_agent or not c_goal:
        raise ValueError("Child Agent/Goal columns not found.")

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

def run_comparison(child_files: List[Path], out_file: Path):
    master_path = None
    for name in MASTER_FILES_CANDIDATES:
        p = Path(name)
        if p.exists():
            master_path = p
            break
    if master_path is None:
        raise FileNotFoundError(f"Master file not found. Looked for: {MASTER_FILES_CANDIDATES}")

    master_df = pd.read_excel(master_path)
    with pd.ExcelWriter(out_file, engine="xlsxwriter") as writer:
        summary_rows = []
        for child_path in child_files:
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

# ------------------------------- Main -------------------------------
def main():
    args = _parse_args()
    img_dir = Path.cwd().parent / args.img_dir
    # Keep only valid/known models
    models = [m for m in args.models if m in _VALID_MODELS]
    if not models:
        raise ValueError(f"No valid models selected. Valid: {sorted(_VALID_MODELS)}")
    gpt5_effort = args.effort  # "low" or "medium"

    print(f"Running on {img_dir.resolve()} with models: {models} | GPT-5 effort: {gpt5_effort}")
    t0 = time.perf_counter()
    result_files = run_batch(img_dir, models, args.threads, gpt5_effort)
    run_comparison(result_files, Path.cwd() / "results_accuracy.xlsx")
    print(f"\nTotal time: {(time.perf_counter()-t0)/60:.2f} min")

if __name__ == "__main__":
    main()
