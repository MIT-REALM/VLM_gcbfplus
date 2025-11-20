#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Text-only waypoint generation + validation across GPT-4-Turbo (2024-04-09), GPT-5, GPT-3.5.
- Reads environment geometries from an Excel (agent, goal, obstacles)
- Calls GPT models to get waypoints
- Validates collisions vs obstacles
- Saves per-model raw + validated Excel sheets
- Writes a combined summary workbook
- Plots each environment with valid (blue) / invalid (red) marks in next_check_<model>/

python waypoints_LLM.py --env-xlsx new_minor_grid_off/environments_log.xlsx --out-dir new_minor_grid_off --threads 5 --models gpt-5 --gpt5-effort low

"""

import os
import re
import json
import math
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests  # HTTP fallback for /v1/responses if SDK is old
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from openai import OpenAI

# -------------------- CLI --------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Text-only waypoint generation + validation across GPT-4-Turbo, GPT-5, GPT-3.5."
    )
    ap.add_argument("--env-xlsx", type=str,
                    default="new_minor_grid_off/environments_log.xlsx",
                    help="Path to environments_log.xlsx")
    ap.add_argument("--out-dir", type=str, default="new_minor_grid_off",
                    help="Folder to write outputs")
    ap.add_argument("--threads", type=int, default=5,
                    help="Concurrent environments per model")
    ap.add_argument("--models", nargs="*", default=None,
                    help=("Space-separated list of models to run. "
                          "If omitted, runs all. "
                          "Options: gpt-4-turbo-2024-04-09 gpt-5 gpt-3.5-turbo"))
    ap.add_argument("--gpt5-effort", type=str, default="minimal",
                    choices=["minimal", "low", "medium", "high"],
                    help="Reasoning effort for GPT-5 (default: minimal).")
    return ap.parse_args()

# -------------------- CONFIG --------------------
MAX_TOKENS   = 800         # chat models only
TEMPERATURE  = 0.0         # chat models only
SNAP_GRID    = 0.5
GRID_MIN, GRID_MAX = 0.0, 10.0
EPS = 1e-9

MODELS = {
    "gpt-4-turbo-2024-04-09": {"api": "chat"},
    "gpt-5":                  {"api": "responses"},  # GPT-5 via Responses API
    "gpt-3.5-turbo":          {"api": "chat"},
}

# -------------------- OPENAI --------------------
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set.")
client = OpenAI(api_key=api_key)

# -------------------- NUMERIC HELPERS --------------------

def snap(val: float, step: float = SNAP_GRID) -> float:
    return round(round(val / step) * step, 2)

def clamp(x: float, lo: float = GRID_MIN, hi: float = GRID_MAX) -> float:
    return max(lo, min(hi, x))

# -------------------- PARSERS --------------------

def parse_xy_tuple(s: str) -> Tuple[float, float]:
    t = literal_eval(str(s))
    return (float(t[0]), float(t[1]))

def parse_obstacle_cell(s: Any) -> Optional[List[Tuple[float, float]]]:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return None
    if isinstance(s, list):
        pts = [(float(a), float(b)) for (a, b) in s]
    else:
        pts = literal_eval(str(s))
        pts = [(float(a), float(b)) for (a, b) in pts]
    if len(pts) == 0:
        return None
    if len(pts) == 2:
        (x1, y1), (x2, y2) = pts
        xmin, xmax = sorted([x1, x2])
        ymin, ymax = sorted([y1, y2])
        return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    return pts

# -------------------- GEOMETRY --------------------

def orientation(a, b, c) -> int:
    val = (b[1]-a[1])*(c[0]-b[0]) - (b[0]-a[0])*(c[1]-b[1])
    if abs(val) < EPS:
        return 0
    return 1 if val > 0 else 2

def on_segment(a, b, c) -> bool:
    return (min(a[0], c[0]) - EPS <= b[0] <= max(a[0], c[0]) + EPS and
            min(a[1], c[1]) - EPS <= b[1] <= max(a[1], c[1]) + EPS)

def segments_intersect(p1, q1, p2, q2) -> bool:
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment(p1, p2, q1):
        return True
    if o2 == 0 and on_segment(p1, q2, q1):
        return True
    if o3 == 0 and on_segment(p2, p1, q2):
        return True
    if o4 == 0 and on_segment(p2, q1, q2):
        return True
    return False

def point_in_polygon_inclusive(pt, poly: List[Tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1) % n]
        # boundary check
        if segments_intersect((x1, y1), (x2, y2), (x, y), (x, y)):
            return True
        # ray casting
        if ((y1 > y) != (y2 > y)):
            xints = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x <= xints + 1e-12:
                inside = not inside
    return inside

def segment_intersects_polygon_inclusive(a, b, poly) -> bool:
    n = len(poly)
    for i in range(n):
        c = poly[i]
        d = poly[(i+1) % n]
        if segments_intersect(a, b, c, d):
            return True
    return False

# -------------------- I/O + environment reading --------------------

def read_environments(xlsx_path: Path) -> List[Dict[str, Any]]:
    df = pd.read_excel(xlsx_path)
    # Expected columns: image, agent, goal, obstacle1..obstacleN
    cols = [c for c in df.columns]
    obs_cols = [c for c in cols if str(c).strip().lower().startswith("obstacle")]

    envs: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        image = row.get("image", None)
        agent = parse_xy_tuple(row.get("agent position", row.get("agent", row.get("Agent", "(0,0)"))))
        goal  = parse_xy_tuple(row.get("goal position",  row.get("goal",  row.get("Goal",  "(10,10)"))))
        obstacles: List[List[Tuple[float, float]]] = []
        for c in obs_cols:
            poly = parse_obstacle_cell(row.get(c))
            if poly:
                obstacles.append(poly)
        envs.append({"image": image, "agent": agent, "goal": goal, "obstacles": obstacles})
    return envs

# -------------------- Prompt --------------------

_JSON_BLOCK_RE = re.compile(r"###OUTPUT_START###(.*?)###OUTPUT_END###", re.DOTALL)

def make_prompt(agent, goal, obstacles) -> str:
    lines = []
    lines.append("You will receive a 2D grid world (0..10 in both x,y). Grid step = 0.5.")
    lines.append("Waypoints must lie on the 0.5 grid, within [0,10]×[0,10]. Avoid obstacle interiors and boundaries.")
    lines.append("Coordinates are (x,y), origin at bottom-left (0,0), y increases upward.")
    lines.append(f"Agent start: {agent}")
    lines.append(f"Goal: {goal}")
    lines.append("Obstacles (CCW polygons, axis-aligned edges):")
    for i, poly in enumerate(obstacles, 1):
        lines.append(f"  obstacle{i}: {poly}")
    lines.append("")
    lines.append("Output strictly in JSON between the exact markers below:")
    lines.append("###OUTPUT_START###")
    lines.append('{ "waypoints": [[x1,y1],[x2,y2], ...] }')
    lines.append("###OUTPUT_END###")
    return "\n".join(lines)

def extract_json_block(text: str) -> Dict[str, Any]:
    m = _JSON_BLOCK_RE.search(text or "")
    if not m:
        brace = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not brace:
            raise ValueError("No JSON block returned.")
        raw = brace.group(0)
    else:
        raw = m.group(1).strip()
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(raw.replace("'", '"'))

# -------------------- OpenAI calls --------------------

def call_model(model: str, prompt: str, gpt5_effort: str = "minimal") -> str:
    api = MODELS[model]["api"]

    if api == "responses":  # GPT-5 with reasoning effort
        # Try SDK first
        try:
            r = client.responses.create(
                model=model,
                reasoning={"effort": gpt5_effort},   # minimal/low/medium/high
                input=[{
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                }],
            )
            return getattr(r, "output_text", "") or ""
        except AttributeError:
            # SDK too old -> raw HTTP fallback
            url = "https://api.openai.com/v1/responses"
            headers = {
                "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "reasoning": {"effort": gpt5_effort},
                "input": [{
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                }],
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            j = resp.json()
            if j.get("output_text"):
                return j["output_text"]
            parts = []
            for item in j.get("output", []) or []:
                for c in item.get("content", []) or []:
                    if c.get("type") in ("output_text", "text"):
                        parts.append(c.get("text", ""))
            return "".join(parts).strip()

    # Chat models (GPT-4-Turbo, GPT-3.5)
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    msg = r.choices[0].message
    return getattr(msg, "content", "") or ""

# -------------------- Normalization + validation --------------------

def normalize_waypoints(waypoints: List[List[float]]) -> List[Tuple[float, float]]:
    out = []
    for w in waypoints:
        x = clamp(snap(float(w[0])), GRID_MIN, GRID_MAX)
        y = clamp(snap(float(w[1])), GRID_MIN, GRID_MAX)
        out.append((x, y))
    return out

# -------------------- Plotting --------------------

def _round_pt(p: Tuple[float, float]) -> Tuple[float, float]:
    return (round(p[0], 3), round(p[1], 3))

def plot_scene(image_name: str,
               agent: Tuple[float, float],
               goal: Tuple[float, float],
               obstacles: List[List[Tuple[float, float]]],
               waypoints: List[Tuple[float, float]],
               invalid_points: List[Tuple[float, float]],
               bad_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
               out_path: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for poly in obstacles:
        xs = [p[0] for p in poly] + [poly[0][0]]
        ys = [p[1] for p in poly] + [poly[0][1]]
        ax.fill(xs, ys, color="#000000", alpha=0.9)
    ax.scatter([agent[0]], [agent[1]], marker="o", s=80, label="agent")
    ax.scatter([goal[0]], [goal[1]], marker="*", s=120, label="goal")
    path = [agent] + waypoints + [goal]
    bad_norm = {(_round_pt(a), _round_pt(b)) for (a, b) in bad_segments}
    for i in range(len(path) - 1):
        a, b = path[i], path[i+1]
        pair = (_round_pt(a), _round_pt(b))
        color = "red" if pair in bad_norm else "blue"
        ax.plot([a[0], b[0]], [a[1], b[1]], linewidth=3, color=color)
    inv_set = {_round_pt(p) for p in invalid_points}
    for w in waypoints:
        ax.scatter([w[0]], [w[1]], s=50, color=("red" if _round_pt(w) in inv_set else "blue"))
    ax.set_xlim(GRID_MIN, GRID_MAX)
    ax.set_ylim(GRID_MIN, GRID_MAX)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(int(GRID_MIN), int(GRID_MAX) + 1))
    ax.set_yticks(range(int(GRID_MIN), int(GRID_MAX) + 1))
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    red_dot = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
                         markersize=8, label='invalid wp/segment')
    handles.append(red_dot)
    labels.append('invalid wp/segment')
    ax.legend(handles, labels, loc="upper right")
    ax.set_title(image_name)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

# -------------------- Per-model run --------------------

def run_for_model(model: str, envs: List[Dict[str, Any]], out_dir: Path, threads: int, gpt5_effort: str) -> Dict[str, Any]:
    raw_dir = out_dir / "Model_results"
    val_dir = out_dir / "Model_results"
    plot_dir = out_dir / f"next_check_{model}"
    for d in (raw_dir, val_dir, plot_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_xlsx = raw_dir / f"results_text_{model}.xlsx"
    val_xlsx = val_dir / f"results_text_{model}_validated.xlsx"

    def process_env(env_idx_env):
        idx, env = env_idx_env
        agent = env["agent"]; goal = env["goal"]; obstacles = env["obstacles"]
        prompt = make_prompt(agent, goal, obstacles)
        txt = call_model(model, prompt, gpt5_effort=gpt5_effort)
        data = extract_json_block(txt)
        waypoints = data.get("waypoints", [])
        if not isinstance(waypoints, list):
            raise ValueError("Missing or invalid 'waypoints' array.")
        wps = normalize_waypoints(waypoints)

        inv_pts = 0
        inv_pt_list: List[Tuple[float, float]] = []
        for w in wps:
            if any(point_in_polygon_inclusive(w, poly) for poly in obstacles):
                inv_pts += 1
                inv_pt_list.append(w)
        pts = [agent] + wps + [goal]
        bad_segs = 0
        bad_pairs = []
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            hit = any(segment_intersects_polygon_inclusive(a, b, poly) for poly in obstacles)
            if hit:
                bad_segs += 1
                bad_pairs.append((a, b))
        is_valid = (inv_pts == 0 and bad_segs == 0)

        img_name = env["image"] or f"env_{idx:03d}"
        plot_scene(img_name, agent, goal, obstacles, wps, inv_pt_list,
                   bad_pairs, plot_dir / f"{img_name.replace('.png','')}.png")

        return {
            "Image": img_name,
            "Model": model,
            "Agent": agent,
            "Goal": goal,
            "Waypoints": wps,
            "NumWaypoints": len(wps),
            "Valid": bool(is_valid),
            "NumInvalidPoints": inv_pts,
            "NumBadSegments": bad_segs,
            **{f"Obstacle{i}": obstacles[i-1] for i in range(1, len(obstacles)+1)}
        }

    rows: List[Dict] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(process_env, (i, env)): (i, env) for i, env in enumerate(envs, 1)}
        for fut in as_completed(futures):
            i, env = futures[fut]
            try:
                rows.append(fut.result())
                print(f"[{model}] {i:03d} OK")
            except Exception as e:
                rows.append({
                    "Image": env["image"] or f"env_{i:03d}",
                    "Model": model,
                    "Agent": env["agent"],
                    "Goal": env["goal"],
                    "Waypoints": [],
                    "NumWaypoints": 0,
                    "Valid": False,
                    "NumInvalidPoints": 0,
                    "NumBadSegments": 0,
                    "Error": str(e),
                })
                print(f"[{model}] {i:03d} ERR -> {e}")

    raw_df = pd.DataFrame(rows)
    with pd.ExcelWriter(raw_xlsx, engine="openpyxl") as xw:
        raw_df.to_excel(xw, index=False, sheet_name=model)

    val_df = raw_df.copy()
    with pd.ExcelWriter(val_xlsx, engine="openpyxl") as xw:
        val_df.to_excel(xw, index=False, sheet_name="validated")
        total = len(val_df)
        valid = int(val_df["Valid"].sum())
        acc = valid / max(1, total)
        pd.DataFrame([{"Model": model, "Total": total, "Valid": valid, "Accuracy": acc}]).to_excel(
            xw, index=False, sheet_name="summary"
        )

    elapsed = time.perf_counter() - t0
    print(f"[{model}] wrote: {raw_xlsx.name}, {val_xlsx.name}  (elapsed {elapsed:.2f}s)")
    return {
        "model": model,
        "total": len(rows),
        "valid": int(sum(1 for r in rows if r.get("Valid"))),
        "accuracy": (sum(1 for r in rows if r.get("Valid")) / max(1, len(rows))),
        "raw_xlsx": raw_xlsx,
        "val_xlsx": val_xlsx,
    }

# -------------------- Combined summary --------------------

def write_combined(all_stats: List[Dict[str, Any]], out_dir: Path):
    combo_xlsx = out_dir / "results_text_accuracy_all_models.xlsx"
    with pd.ExcelWriter(combo_xlsx, engine="openpyxl") as xw:
        rows = []
        for s in all_stats:
            rows.append({
                "Model": s["model"],
                "Total": s["total"],
                "Valid": s["valid"],
                "Accuracy": s["accuracy"],
                "Raw_File": s["raw_xlsx"].name,
                "Validated_File": s["val_xlsx"].name,
            })
        pd.DataFrame(rows).to_excel(xw, index=False, sheet_name="summary")
        for s in all_stats:
            df = pd.read_excel(s["val_xlsx"], sheet_name="validated")
            df.to_excel(xw, index=False, sheet_name=s["model"][:31])
    print(f"[ALL] Wrote combined accuracy: {combo_xlsx.name}")

# -------------------- Main --------------------

def main():
    args = parse_args()
    env_xlsx = Path.cwd().parent / args.env_xlsx

    out_dir = Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)

    envs = read_environments(env_xlsx)

    valid = list(MODELS.keys())
    models_to_run = args.models if args.models else valid
    unknown = [m for m in models_to_run if m not in valid]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Valid options: {valid}")

    all_stats = []
    for model in models_to_run:
        stats = run_for_model(model, envs, out_dir, args.threads, args.gpt5_effort)
        all_stats.append(stats)

    write_combined(all_stats, out_dir)

if __name__ == "__main__":
    main()
