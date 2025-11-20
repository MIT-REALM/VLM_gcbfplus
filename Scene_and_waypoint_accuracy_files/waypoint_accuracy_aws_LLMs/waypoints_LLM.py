#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
waypoint_gpt_LLM.py
One-shot Claude (AWS Bedrock) text pipeline:
  1) Read environments (agent/goal/obstacles) from Excel
  2) Query Claude 3 Haiku (text-only) for waypoints
  3) Write raw results Excel
  4) Validate paths (points/segments touching obstacles are invalid)
  5) Write validated Excel + per-image plots

"""

"""
python waypoints_LLM.py --env-xlsx new_minor_grid_off/environments_log.xlsx --out-dir new_minor_grid_off --aws-profile MyProfile1 --region us-east-1 --threads 5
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

import boto3
from botocore.exceptions import BotoCoreError, ClientError, ProfileNotFound, NoCredentialsError
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- CLI ----------------
def parse_args():
    ap = argparse.ArgumentParser(description="Claude Haiku (Bedrock) text-only waypoints + validation (one shot).")
    ap.add_argument("--env-xlsx", type=str, default="new_minor_grid_off/environments_log.xlsx",
                    help="Path to environments_log.xlsx")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Output directory (default: same folder as env-xlsx)")
    ap.add_argument("--aws-profile", type=str, default=os.getenv("AWS_PROFILE", "MyProfile1"),
                    help="AWS profile name")
    ap.add_argument("--region", type=str, default=os.getenv("AWS_REGION", "us-east-1"),
                    help="AWS region (Bedrock-enabled)")
    ap.add_argument("--threads", type=int, default=5, help="Concurrency for environments")
    return ap.parse_args()

# ---------------- CONFIG ----------------
MODEL_NAME  = "claude-3-Haiku"
MODEL_ID    = "anthropic.claude-3-haiku-20240307-v1:0"

MAX_TOKENS  = 800
TEMPERATURE = 0.0

SNAP_GRID = 0.5
GRID_MIN, GRID_MAX = 0.0, 10.0
EPS = 1e-9

# ---------------- Bedrock client ----------------
def bedrock_client(profile: str, region: str):
    try:
        if profile and profile != "default":
            session = boto3.Session(profile_name=profile, region_name=region)
        else:
            session = boto3.Session(region_name=region)
        return session.client("bedrock-runtime", region_name=region)
    except ProfileNotFound as e:
        raise RuntimeError(f"AWS profile '{profile}' not found.") from e
    except NoCredentialsError as e:
        raise RuntimeError("No AWS credentials available.") from e

# ---------------- Numeric helpers ----------------
def snap(val: float, step: float = SNAP_GRID) -> float:
    return round(round(val / step) * step, 2)

def clamp(x: float, lo: float = GRID_MIN, hi: float = GRID_MAX) -> float:
    return max(lo, min(hi, x))

# ---------------- Parsers ----------------
def parse_xy_tuple(s: str) -> Tuple[float, float]:
    t = literal_eval(str(s))
    return (float(t[0]), float(t[1]))

def parse_obstacle_cell(s: Any) -> Optional[List[Tuple[float, float]]]:
    """
    Two points -> rectangle -> 4-vertex polygon (CCW rect)
    >=3 points -> polygon as-is
    """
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

def infer_obstacle_columns(df: pd.DataFrame) -> List[str]:
    return sorted([c for c in df.columns if str(c).lower().strip().startswith("obstacle")],
                  key=lambda x: (len(str(x)), str(x)))

def read_environments(excel_path: Path) -> List[Dict[str, Any]]:
    df = pd.read_excel(excel_path)
    colmap = {c.lower().strip(): c for c in df.columns}
    def pick(*names):
        for n in names:
            if n in colmap: return colmap[n]
        raise KeyError(f"Missing required column; tried {names}")

    col_image = colmap.get("image")
    col_agent = pick("agent position", "agent", "agent_position")
    col_goal  = pick("goal position", "goal", "goal_position")
    ob_cols   = infer_obstacle_columns(df)

    envs = []
    for _, row in df.iterrows():
        image = str(row[col_image]) if col_image else ""
        agent = parse_xy_tuple(str(row[col_agent]))
        goal  = parse_xy_tuple(str(row[col_goal]))
        obstacles = []
        for oc in ob_cols:
            try:
                poly = parse_obstacle_cell(row.get(oc, None))
            except Exception:
                poly = None
            if poly and len(poly) >= 3:
                obstacles.append(poly)
        envs.append({"image": image, "agent": agent, "goal": goal, "obstacles": obstacles})
    return envs

# ---------------- Geometry (inclusive boundary = invalid) ----------------
def orientation(a, b, c) -> int:
    val = (b[1]-a[1])*(c[0]-b[0]) - (b[0]-a[0])*(c[1]-b[1])
    if abs(val) < EPS: return 0
    return 1 if val > 0 else 2

def on_segment_inclusive(a, b, c) -> bool:
    if orientation(a, b, c) != 0:
        return False
    return (min(a[0], b[0]) - EPS <= c[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= c[1] <= max(a[1], b[1]) + EPS)

def segments_intersect_inclusive(p1, p2, p3, p4) -> bool:
    o1 = orientation(p1, p2, p3)
    o2 = orientation(p1, p2, p4)
    o3 = orientation(p3, p4, p1)
    o4 = orientation(p3, p4, p2)
    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_segment_inclusive(p1, p2, p3): return True
    if o2 == 0 and on_segment_inclusive(p1, p2, p4): return True
    if o3 == 0 and on_segment_inclusive(p3, p4, p1): return True
    if o4 == 0 and on_segment_inclusive(p3, p4, p2): return True
    return False

def point_on_polygon_boundary(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i+1) % n]
        if on_segment_inclusive(a, b, pt):
            return True
    return False

def point_in_polygon_inclusive(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    if point_on_polygon_boundary(pt, poly):
        return True
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i+1) % n]
        if ((y1 > y) != (y2 > y)):
            x_int = (x2 - x1) * (y - y1) / (y2 - y1 + EPS) + x1
            if x_int > x:
                inside = not inside
    return inside

def segment_intersects_polygon_inclusive(a: Tuple[float,float], b: Tuple[float,float],
                                         poly: List[Tuple[float,float]]) -> bool:
    if point_in_polygon_inclusive(a, poly) or point_in_polygon_inclusive(b, poly):
        return True
    n = len(poly)
    for i in range(n):
        c = poly[i]; d = poly[(i+1) % n]
        if segments_intersect_inclusive(a, b, c, d):
            return True
    return False

# ---------------- Prompt & parsing ----------------
def make_prompt(agent: Tuple[float,float],
                goal: Tuple[float,float],
                obstacles: List[List[Tuple[float,float]]]) -> str:
    lines = []
    lines.append("You are a path-planning assistant for a 2D 10×10 world with axis-aligned gridlines every 0.5 units.")
    lines.append("Coordinates are (x,y), origin at bottom-left (0,0), y increases upward.")
    lines.append(f"Agent start: {agent}")
    lines.append(f"Goal: {goal}")
    lines.append("Obstacles (CCW polygons, axis-aligned edges):")
    for i, poly in enumerate(obstacles, 1):
        lines.append(f"  obstacle{i}: {poly}")
    lines.append("")
    lines.append("Task:")
    lines.append("- Return a short sequence of waypoints from Agent to Goal that avoids all obstacle interiors and boundaries.")
    lines.append("- Waypoints must lie on the 0.5 grid, within [0,10]×[0,10]. Prefer orthogonal moves.")
    lines.append("")
    lines.append("Output strictly in JSON between the exact markers below:")
    lines.append("###OUTPUT_START###")
    lines.append('{ "waypoints": [[x1,y1],[x2,y2], ...] }')
    lines.append("###OUTPUT_END###")
    return "\n".join(lines)

_JSON_BLOCK_RE = re.compile(r"###OUTPUT_START###(.*?)###OUTPUT_END###", re.DOTALL)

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

def normalize_waypoints(waypoints: List[List[float]]) -> List[Tuple[float,float]]:
    out = []
    for pt in waypoints:
        x = clamp(snap(float(pt[0])))
        y = clamp(snap(float(pt[1])))
        out.append((x, y))
    cleaned = []
    for p in out:
        if not cleaned or p != cleaned[-1]:
            cleaned.append(p)
    return cleaned

# ---------------- Validation helpers (per-image overlay) ----------------
def _round_pt(p, nd=3):
    return (round(p[0], nd), round(p[1], nd))

def invalid_points_and_segments(agent: Tuple[float,float],
                                goal: Tuple[float,float],
                                waypoints: List[Tuple[float,float]],
                                obstacles: List[List[Tuple[float,float]]]):
    """Return (invalid_points, bad_segments)."""
    # Invalid points
    invalid_points = []
    for w in waypoints:
        if any(point_in_polygon_inclusive(w, poly) for poly in obstacles):
            invalid_points.append(w)

    # Segment checks
    pts = [agent] + waypoints + [goal]
    bad_segments = []
    for i in range(len(pts)-1):
        a, b = pts[i], pts[i+1]
        if any(segment_intersects_polygon_inclusive(a, b, poly) for poly in obstacles):
            bad_segments.append((a, b))
    return invalid_points, bad_segments

def plot_scene(image_name: str,
               agent: Tuple[float,float],
               goal: Tuple[float,float],
               obstacles_vertices: List[List[Tuple[float,float]]],
               waypoints: List[Tuple[float,float]],
               invalid_points: List[Tuple[float,float]],
               bad_segments: List[Tuple[Tuple[float,float], Tuple[float,float]]],
               out_path: Path):
    fig, ax = plt.subplots(figsize=(7,7))

    # Obstacles
    for poly in obstacles_vertices:
        xs = [p[0] for p in poly] + [poly[0][0]]
        ys = [p[1] for p in poly] + [poly[0][1]]
        ax.plot(xs, ys, color="black", linewidth=2)

    # Agent & Goal
    ax.scatter([agent[0]], [agent[1]], s=80, label="agent")
    ax.scatter([goal[0]], [goal[1]], marker="*", s=120, label="goal")

    # Path segments (bad red, good blue)
    path = [agent] + waypoints + [goal]
    bad_norm = {(_round_pt(a), _round_pt(b)) for (a,b) in bad_segments}
    for i in range(len(path)-1):
        a, b = path[i], path[i+1]
        pair = (_round_pt(a), _round_pt(b))
        color = "red" if pair in bad_norm else "blue"
        ax.plot([a[0], b[0]], [a[1], b[1]], linewidth=3, color=color)

    # Waypoints (invalid red, valid blue)
    inv_set = {_round_pt(p) for p in invalid_points}
    for w in waypoints:
        ax.scatter([w[0]], [w[1]], s=50, color=("red" if _round_pt(w) in inv_set else "blue"))

    # Cosmetics
    ax.set_xlim(GRID_MIN, GRID_MAX)
    ax.set_ylim(GRID_MIN, GRID_MAX)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(int(GRID_MIN), int(GRID_MAX)+1))
    ax.set_yticks(range(int(GRID_MIN), int(GRID_MAX)+1))
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    red_dot = plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='red',
                         markersize=8, label='invalid wp/segment')
    handles.append(red_dot); labels.append('invalid wp/segment')
    ax.legend(handles, labels, loc="upper right")
    ax.set_title(image_name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

# ---------------- Bedrock call ----------------
def call_claude_text_bedrock(brt, model_id: str, prompt: str) -> str:
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ],
    }
    try:
        resp = brt.invoke_model(
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(resp["body"].read())
        parts = []
        for block in payload.get("content", []):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    except (BotoCoreError, ClientError, KeyError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Bedrock error: {e}")

# ---------------- Per-env processing ----------------
def process_env(idx_env, brt, out_plot_dir: Path):
    idx, env = idx_env
    agent = env["agent"]; goal = env["goal"]; obstacles = env["obstacles"]
    prompt = make_prompt(agent, goal, obstacles)

    try:
        txt = call_claude_text_bedrock(brt, MODEL_ID, prompt)
        data = extract_json_block(txt)
        waypoints = data.get("waypoints", [])
        if not isinstance(waypoints, list):
            raise ValueError("Missing or invalid 'waypoints' array.")
        wps = normalize_waypoints(waypoints)
    except Exception as e:
        wps = []
        err = f"LLM/Parse error: {e}"
        print(f"[{MODEL_NAME}] {idx:03d} ERR -> {err}")
        invalid_points, bad_segments = [], []
        is_valid = False
        return {
            "Image": env["image"] or f"env_{idx:03d}",
            "Model": MODEL_NAME,
            "Agent": env["agent"],
            "Goal": env["goal"],
            "Waypoints": wps,
            "NumWaypoints": 0,
            "Valid": bool(is_valid),
            "NumInvalidPoints": 0,
            "NumBadSegments": 0,
            "Error": err,
            **{f"Obstacle{i}": obstacles[i-1] for i in range(1, len(obstacles)+1)}
        }

    # validate
    invalid_points, bad_segments = invalid_points_and_segments(agent, goal, wps, obstacles)
    is_valid = (len(invalid_points) == 0 and len(bad_segments) == 0)

    # plot
    img_name = env["image"] or f"env_{idx:03d}"
    obstacles_vertices = obstacles
    try:
        plot_scene(img_name, agent, goal, obstacles_vertices, wps,
                   invalid_points, bad_segments,
                   out_plot_dir / f"{img_name.replace('.png','')}.png")
    except Exception as e:
        # non-fatal plotting error
        pass

    print(f"[{MODEL_NAME}] {idx:03d} OK -> {'VALID' if is_valid else 'INVALID'}")
    return {
        "Image": img_name,
        "Model": MODEL_NAME,
        "Agent": agent,
        "Goal": goal,
        "Waypoints": wps,
        "NumWaypoints": len(wps),
        "Valid": bool(is_valid),
        "NumInvalidPoints": len(invalid_points),
        "NumBadSegments": len(bad_segments),
        **{f"Obstacle{i}": obstacles[i-1] for i in range(1, len(obstacles)+1)}
    }

# ---------------- Main ----------------
def main():
    args = parse_args()
    env_xlsx = Path.cwd().parent / args.env_xlsx

    out_dir = Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)

    # client
    brt = bedrock_client(args.aws_profile, args.region)

    # read envs
    envs = read_environments(env_xlsx)

    # paths
    raw_xlsx = out_dir / f"results_text_{MODEL_NAME.replace('.', '_').replace('-', '_')}.xlsx"
    val_xlsx = out_dir / f"results_text_{MODEL_NAME.replace('.', '_').replace('-', '_')}_validated.xlsx"
    plot_dir = out_dir / f"next_check_{MODEL_NAME.replace('.', '_').replace('-', '_')}"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # run (concurrent)
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {pool.submit(process_env, (i, env), brt, plot_dir): (i, env)
                   for i, env in enumerate(envs, 1)}
        for fut in as_completed(futures):
            rows.append(fut.result())

    # write raw results
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(raw_xlsx, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="claude_text_bedrock")
        total = len(df)
        valid = int(df["Valid"].sum())
        acc = valid / max(1, total)
        pd.DataFrame([{"Model": MODEL_NAME, "Total": total, "Valid": valid, "Accuracy": acc}]).to_excel(
            xw, index=False, sheet_name="summary"
        )
    print(f"[RAW] wrote: {raw_xlsx.name}")

    # validated Excel (same rows; already validated per-row)
    with pd.ExcelWriter(val_xlsx, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="validated")
        total = len(df)
        valid = int(df["Valid"].sum())
        acc = valid / max(1, total)
        pd.DataFrame([{"Model": MODEL_NAME, "Total": total, "Valid": valid, "Accuracy": acc}]).to_excel(
            xw, index=False, sheet_name="summary"
        )
    print(f"[VALIDATED] wrote: {val_xlsx.name}  (elapsed {(time.perf_counter()-t0):.2f}s)")

if __name__ == "__main__":
    main()


