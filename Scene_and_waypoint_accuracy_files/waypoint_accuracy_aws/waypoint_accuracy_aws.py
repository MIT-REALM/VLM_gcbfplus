#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
All-in-one pipeline:
1) Call Anthropic models on AWS Bedrock to extract scene JSON + waypoints (rate-limited, parallel).
2) Save one Excel per model with Agent/Goal/Obstacles/Waypoints + violations.
3) Render overlay PNGs (scene + waypoints; invalid points/segments in red).
4) Compute waypoint accuracy metrics across the generated Excels → waypoints_accuracy.xlsx.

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
Command to execute: python waypoint_accuracy_aws.py --img-dir new_minor_grid_off --threads 5
"""
import os
import re
import ast
import math
import json
import time
import random
import base64
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, ProfileNotFound

import pandas as pd
import numpy as np

# ----------------------------- CLI -----------------------------
import argparse
def _parse_args():
    ap = argparse.ArgumentParser(description="Bedrock scene extraction + overlays + waypoint accuracy (one shot).")
    ap.add_argument("--img-dir", type=str, default="new_minor_grid_off", help="Folder with .png images")
    ap.add_argument("--models", nargs="*", default=[
        "opus_4.1","sonnet_3.5","haiku_3","opus_3","sonnet_3"
    ], help="Subset to run from: opus_4.1, sonnet_3.5, haiku_3, opus_3, sonnet_3")
    ap.add_argument("--threads", type=int, default=5, help="Max parallel model calls per image")
    ap.add_argument("--region", type=str, default=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    return ap.parse_args()

# -------------------- Models, Profiles, Region ------------------
MODEL_TO_ARN = {
    "opus_4.1":   "us.anthropic.claude-opus-4-1-20250805-v1:0",
    "sonnet_3.5": "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "haiku_3":    "anthropic.claude-3-haiku-20240307-v1:0",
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

# ---------------- Per-model pacing & concurrency ----------------
DEFAULT_LIMITS = {
    "us.anthropic.claude-opus-4-1-20250805-v1:0":   {"concurrency": 1, "min_interval": 1.8},
    "anthropic.claude-3-5-sonnet-20240620-v1:0":    {"concurrency": 2, "min_interval": 0.8},
    "anthropic.claude-3-haiku-20240307-v1:0":       {"concurrency": 3, "min_interval": 0.5},
    "us.anthropic.claude-3-opus-20240229-v1:0":     {"concurrency": 1, "min_interval": 1.8},
    "anthropic.claude-3-sonnet-20240229-v1:0":      {"concurrency": 2, "min_interval": 0.8},
}
def _env_limit(model_id: str, key: str, default):
    env_key = f"BEDROCK_LIMIT_{model_id.replace('-','_').replace(':','_').replace('.','_').upper()}_{key}"
    v = os.getenv(env_key)
    if v is None: return default
    try: return type(default)(v)
    except: return default

class _Limiter:
    def __init__(self, defaults: dict):
        self._sems, self._locks, self._next, self._limits = {}, {}, {}, {}
        self._g = threading.Lock()
        for mid, lim in defaults.items():
            c = max(1, int(_env_limit(mid, "CONCURRENCY", lim["concurrency"])))
            d = float(_env_limit(mid, "MIN_INTERVAL", lim["min_interval"]))
            self._sems[mid] = threading.Semaphore(c)
            self._locks[mid] = threading.Lock()
            self._next[mid] = 0.0
            self._limits[mid] = {"concurrency": c, "min_interval": d}
    def acquire(self, model_id: str):
        with self._g:
            if model_id not in self._sems:
                self._sems[model_id] = threading.Semaphore(1)
                self._locks[model_id] = threading.Lock()
                self._next[model_id]  = 0.0
                self._limits[model_id] = {"concurrency": 1, "min_interval": 2.0}
        self._sems[model_id].acquire()
        with self._locks[model_id]:
            now = time.time()
            wait = max(0.0, self._next[model_id] - now)
            if wait > 0: time.sleep(wait)
            self._next[model_id] = time.time() + self._limits[model_id]["min_interval"]
    def release(self, model_id: str):
        self._sems[model_id].release()

_LIMITER = _Limiter(DEFAULT_LIMITS)

# --------------------- Bedrock client cache ---------------------
_client_cache: Dict[Tuple[str, str], Any] = {}  # (profile, region) -> client
def _get_client(profile: str, region: str):
    key = (profile, region)
    if key in _client_cache: return _client_cache[key]
    try:
        session = boto3.Session(profile_name=profile, region_name=region)
        cfg = Config(retries={"max_attempts": 10, "mode": "standard"},
                     read_timeout=120, connect_timeout=30)
        cli = session.client("bedrock-runtime", region_name=region, config=cfg)
        _client_cache[key] = cli
        return cli
    except ProfileNotFound as e:
        raise RuntimeError(f"AWS profile '{profile}' not found. Configure it: aws configure --profile {profile}") from e
    except NoCredentialsError as e:
        raise RuntimeError(f"Unable to locate credentials for profile '{profile}'.") from e

# -------------------------- IO helpers --------------------------
def _encode_image_b64(image_path: str) -> Tuple[str, str]:
    p = Path(image_path)
    if not p.exists(): raise FileNotFoundError(f"Image not found: {image_path}")
    ext = p.suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        raise ValueError("Image must be .png or .jpg/.jpeg")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return base64.b64encode(p.read_bytes()).decode("utf-8"), mime

# ----------------------- Prompt / schema ------------------------
def _strict_schema() -> str:
    return """
SELF-AUDIT (SILENT)
• Every coordinate ∈ {0.0,0.5,…,10.0} and within [0,10].
• Rectangles: exactly 2 unique x’s and 2 unique y’s; snap inward if needed.
• Edges alternate horizontal/vertical; no diagonals. CCW, start at bottom-left.
• Waypoints: ≥10, spacing ≤1.0, all in set above, not inside obstacles, and no segment crosses any obstacle edge.

FINAL OUTPUT
Return ONLY this JSON between markers:

###OUTPUT_START###
{
  "agent": [x, y],
  "goal": [x, y],
  "obstacles": [
    {"id": "obs_1", "vertices": [[x1,y1],[x2,y2],...]},
    {"id": "obs_2", "vertices": [[x1,y1],[x2,y2],...]}
  ],
  "waypoints": [[x0,y0],[x1,y1],...]
}
###OUTPUT_END###
""".strip()

def _make_prompt() -> str:
    return f"""
You will see an image of a 2D 10×10 world on a white background.
- Obstacles are SOLID BLACK rectilinear shapes (axis-aligned only).
- Agent is a BLUE dot; goal is a GREEN star. Gridlines at integer coords.
- Origin (0,0) bottom-left; y increases upward.

Rules
- Coordinates must be from S = [0.0, 0.5, ..., 10.0].
- Start obstacle vertices at the BOTTOM-LEFT corner. Order CCW.
- Do not merge separate black regions if white gap ≥ 0.4 exists.
- If an edge lies between gridlines, SNAP INWARD to the nearest value in S.

{_strict_schema()}
""".strip()

def _extract_json_from_text(text: str) -> dict:
    if "###OUTPUT_START###" in text and "###OUTPUT_END###" in text:
        text = text.split("###OUTPUT_START###", 1)[1].split("###OUTPUT_END###", 1)[0].strip()
    start = text.find("{")
    if start == -1: raise ValueError("No JSON object found in model response.")
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: return json.loads(text[start:i+1])
    raise ValueError("Unclosed JSON object in model response.")

# ---------------- Geometry + normalization ----------------------
def _snap05(x: float) -> float: return round(float(x)*2.0)/2.0
def _signed_area(vs: List[List[float]]) -> float:
    area = 0.0
    for i in range(len(vs)):
        x1,y1 = vs[i]; x2,y2 = vs[(i+1)%len(vs)]
        area += x1*y2 - x2*y1
    return 0.5*area
def _rotate_to_start(vs, i): return vs[i:]+vs[:i]
def _bottom_left_index(vs): return min(range(len(vs)), key=lambda i:(vs[i][1],vs[i][0]))
def _ensure_ccw_and_bottom_left(vs: List[List[float]]) -> List[List[float]]:
    if len(vs)<3: return vs[:]
    if vs[0]==vs[-1]: vs = vs[:-1]
    bl = _bottom_left_index(vs); v = _rotate_to_start(vs, bl)
    if _signed_area(v) < 0: v = [v[0]] + list(reversed(v[1:]))
    return v

def _validate_and_normalize_scene(scene: dict) -> dict:
    for k in ("agent","goal","obstacles"):
        if k not in scene: raise ValueError(f"Missing key: {k}")
    def _xy(v): return (isinstance(v,(list,tuple)) and len(v)==2
                        and all(isinstance(x,(int,float)) for x in v))
    if not _xy(scene["agent"]) or not _xy(scene["goal"]):
        raise ValueError("agent/goal must be [x,y].")
    ax, ay = _snap05(scene["agent"][0]), _snap05(scene["agent"][1])
    gx, gy = _snap05(scene["goal"][0]),  _snap05(scene["goal"][1])
    for name,(x,y) in (("agent",(ax,ay)),("goal",(gx,gy))):
        if not (0.0<=x<=10.0 and 0.0<=y<=10.0): raise ValueError(f"{name} out of bounds")
    norm_obs = []
    if not isinstance(scene["obstacles"], list): raise ValueError("obstacles must be list")
    for i,ob in enumerate(scene["obstacles"], start=1):
        if not isinstance(ob, dict): raise ValueError(f"obstacle #{i} not object")
        oid = ob.get("id", f"obs_{i}")
        verts = ob.get("vertices", [])
        if not (isinstance(verts, list) and len(verts)>=3): raise ValueError(f"{oid} needs >=3 vertices")
        snap = []
        for v in verts:
            if not (isinstance(v,(list,tuple)) and len(v)==2): raise ValueError(f"{oid} bad vertex {v}")
            x,y = _snap05(v[0]), _snap05(v[1])
            if not (0.0<=x<=10.0 and 0.0<=y<=10.0): raise ValueError(f"{oid} vertex OOB {v}")
            snap.append([x,y])
        snap = _ensure_ccw_and_bottom_left(snap)
        norm_obs.append({"id":str(oid), "vertices": snap})
    # waypoints
    wps = scene.get("waypoints", [])
    norm_wps: List[List[float]] = []
    if isinstance(wps, list):
        for w in wps:
            if isinstance(w,(list,tuple)) and len(w)==2 and all(isinstance(x,(int,float)) for x in w):
                x,y = _snap05(w[0]), _snap05(w[1])
                if 0.0<=x<=10.0 and 0.0<=y<=10.0: norm_wps.append([x,y])
    return {"agent":[ax,ay], "goal":[gx,gy], "obstacles":norm_obs, "waypoints":norm_wps}

# ---------------- Segment/point tests (violations) ----------------
def _point_on_edge(pt, poly):
    x,y = pt; n=len(poly)
    def on_seg(p,q,r):
        return (min(p[0],r[0])-1e-9<=q[0]<=max(p[0],r[0])+1e-9 and
                min(p[1],r[1])-1e-9<=q[1]<=max(p[1],r[1])+1e-9 and
                abs((q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])) < 1e-9)
    for i in range(n):
        a=poly[i]; b=poly[(i+1)%n]
        if on_seg(a,(x,y),b): return True
    return False

def _point_in_poly_strict(pt, poly):
    x,y = pt; inside=False; n=len(poly)
    for i in range(n):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%n]
        if ((y1>y)!=(y2>y)) and (x < (x2-x1)*(y-y1)/(y2-y1+1e-12)+x1):
            inside = not inside
    return inside

def _seg_intersect(a,b,c,d):
    def orient(p,q,r): return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    def on_seg(p,q,r):
        return (min(p[0],r[0])-1e-9<=q[0]<=max(p[0],r[0])+1e-9 and
                min(p[1],r[1])-1e-9<=q[1]<=max(p[1],r[1])+1e-9)
    o1=orient(a,b,c); o2=orient(a,b,d); o3=orient(c,d,a); o4=orient(c,d,b)
    if (o1*o2<0) and (o3*o4<0): return True
    if abs(o1)<1e-9 and on_seg(a,c,b): return True
    if abs(o2)<1e-9 and on_seg(a,d,b): return True
    if abs(o3)<1e-9 and on_seg(c,a,d): return True
    if abs(o4)<1e-9 and on_seg(c,b,d): return True
    return False

def _poly_edges(poly): return [(poly[i], poly[(i+1)%len(poly)]) for i in range(len(poly))]

def _invalid_points_and_segments(scene: Dict):
    obstacles = scene.get("obstacles", [])
    wps = scene.get("waypoints", []) or []
    goal = tuple(scene["goal"]); agent = tuple(scene["agent"])

    def _grazes_from_endpoint(ep, other, poly):
        ex,ey = ep; ox,oy = other
        dx,dy = (ox-ex, oy-ey)
        norm = math.hypot(dx,dy) or 1.0
        t = 1e-3 / norm
        probe = (ex + dx*t, ey + dy*t)
        return _point_on_edge(probe, poly)

    def point_invalid(p):
        pt = tuple(p)
        for ob in obstacles:
            poly = ob["vertices"]
            if _point_in_poly_strict(pt, poly): return True
            if _point_on_edge(pt, poly):
                if pt==goal or pt==agent: return False
                return True
        return False

    invalid_points = [p for p in wps if point_invalid(p)]

    def seg_hits_obstacles_with_endpoint_allowance(p, q):
        p=tuple(p); q=tuple(q)
        for ob in obstacles:
            poly = ob["vertices"]
            hit=False
            for e0,e1 in _poly_edges(poly):
                if _seg_intersect(p,q,e0,e1):
                    hit=True; break
            if not hit: continue
            if q==goal and _point_on_edge(q, poly):
                if not _point_in_poly_strict(p, poly) and not _grazes_from_endpoint(q, p, poly):
                    continue
            if p==agent and _point_on_edge(p, poly):
                if not _point_in_poly_strict(q, poly) and not _grazes_from_endpoint(p, q, poly):
                    continue
            return True
        return False

    bad_segments=[]
    for i in range(len(wps)-1):
        p,q=wps[i], wps[i+1]
        if seg_hits_obstacles_with_endpoint_allowance(p,q):
            bad_segments.append((p,q))
    return invalid_points, bad_segments

# ----------------------- Bedrock call --------------------------
def _call_bedrock(image_path: str, model_key: str, region: str) -> dict:
    if model_key not in MODEL_TO_ARN:
        raise ValueError(f"Unknown model '{model_key}'.")
    model_id = MODEL_TO_ARN[model_key]
    profile = MODEL_TO_PROFILE[model_key]
    client = _get_client(profile, region)

    b64, mime = _encode_image_b64(image_path)
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1000,
        "temperature": 0.0,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": _make_prompt()},
                {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
            ]}
        ]
    }

    _LIMITER.acquire(model_id)
    try:
        last_err=None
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
                raw  = _extract_json_from_text(text)
                return _validate_and_normalize_scene(raw)
            except ClientError as e:
                code = getattr(e, "response", {}).get("Error", {}).get("Code")
                if code == "ThrottlingException" and attempt < 9:
                    sleep = min(8.0, 0.5*(2**attempt) + random.uniform(0.0,0.4))
                    time.sleep(sleep); last_err=e; continue
                last_err=e; break
            except (BotoCoreError, KeyError, json.JSONDecodeError, IndexError, ValueError) as e:
                last_err=e; break
        raise RuntimeError(f"Bedrock error: {last_err}")
    finally:
        _LIMITER.release(model_id)

def extract_scene_from_image(image_path: str, model: str, region: str) -> dict:
    return _call_bedrock(image_path, model_key=model, region=region)

# ------------------- Excel formatting helpers -------------------
def _fmt_xy(xy): return f"({float(xy[0]):.2f},{float(xy[1]):.2f})"
def _fmt_xy_list(lst): return "[" + ", ".join(_fmt_xy(p) for p in lst) + "]"
def _fmt_vertices(verts): return "[" + ", ".join(_fmt_xy(v) for v in verts) + "]"
def _fmt_seg_pairs(pairs): return "[" + ", ".join(f"{_fmt_xy(a)}-{_fmt_xy(b)}" for (a,b) in pairs) + "]"

def _write_model_excel(rows: List[Dict], out_path: Path):
    max_obs = 0
    for r in rows:
        for k in r.keys():
            if k.startswith("Obstacle"):
                try:
                    idx = int(k.replace("Obstacle",""))
                    max_obs = max(max_obs, idx)
                except: pass
    cols = ["Image","Model","Agent","Goal","Waypoints","Invalid points","Segment intersect"] + \
           [f"Obstacle{i}" for i in range(1, max_obs+1)]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns: df[c] = ""
    df = df[cols]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(out_path, index=False)

# ----------------------- Overlay rendering ----------------------
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

def _save_scene_png(scene: Dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6,6), dpi=200)
    ax.set_xlim(0,10); ax.set_ylim(0,10); ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor("white"); ax.grid(True, which='both', linewidth=0.5, alpha=0.3)

    for ob in scene.get("obstacles", []):
        vs = ob.get("vertices", [])
        if len(vs)>=3:
            ax.add_patch(MplPolygon(vs, closed=True, fill=False, linewidth=2, edgecolor="black"))

    ax.scatter([scene["agent"][0]],[scene["agent"][1]], s=40, label="agent", color="tab:blue")
    ax.scatter([scene["goal"][0]],[scene["goal"][1]], s=60, marker="*", label="goal", color="tab:orange")

    invalid_points, bad_segments = _invalid_points_and_segments(scene)
    wps = scene.get("waypoints", []) or []
    if len(wps)>=1:
        bad_set = set((tuple(p),tuple(q)) for (p,q) in bad_segments)
        for i in range(len(wps)-1):
            p,q = wps[i], wps[i+1]
            is_bad = (tuple(p),tuple(q)) in bad_set
            ax.plot([p[0],q[0]],[p[1],q[1]], linewidth=2, color=("red" if is_bad else "tab:blue"), zorder=2)
        bad_pts = {tuple(p) for p in invalid_points}
        gx,gy,bx,by = [],[],[],[]
        for p in wps:
            if tuple(p) in bad_pts: bx.append(p[0]); by.append(p[1])
            else: gx.append(p[0]); gy.append(p[1])
        if gx: ax.scatter(gx,gy,s=14,color="tab:blue",zorder=3)
        if bx: ax.scatter(bx,by,s=16,color="red",zorder=4,label="invalid wp/segment")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

# ---------------------- Batch runner (main) ----------------------
def _call_one(model_name: str, img: Path, region: str, out_overlay_dir: Path) -> Tuple[str, Dict]:
    scene = extract_scene_from_image(str(img), model=model_name, region=region)
    invalid_points, bad_segments = _invalid_points_and_segments(scene)
    row = {
        "Image": img.name,
        "Model": model_name,
        "Agent": _fmt_xy(scene["agent"]),
        "Goal":  _fmt_xy(scene["goal"]),
        "Waypoints": _fmt_xy_list(scene.get("waypoints", [])),
        "Invalid points": _fmt_xy_list(invalid_points),
        "Segment intersect": _fmt_seg_pairs(bad_segments),
    }
    for i, ob in enumerate(scene.get("obstacles", []), start=1):
        row[f"Obstacle{i}"] = _fmt_vertices(ob["vertices"])
    try:
        _save_scene_png(scene, out_overlay_dir / (img.stem + ".png"))
    except Exception as e:
        row["Segment intersect"] += f"  (overlay_err: {e})"
    return model_name, row

def run_pipeline(img_dir: Path, models: List[str], threads: int, region: str) -> List[Path]:
    if not img_dir.exists(): raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")
    images = sorted(img_dir.glob("*.png"))
    if not images: raise FileNotFoundError(f"No PNG images in {img_dir.resolve()}")

    per_model_rows: Dict[str, List[Dict]] = {m: [] for m in models}
    out_excels: List[Path] = []

    for img in images:
        print(f"\n=== {img.name} ===")
        with ThreadPoolExecutor(max_workers=min(threads, len(models))) as pool:
            futures = {pool.submit(_call_one, m, img, region, Path.cwd() / f"overlays_{m}"): m for m in models}
            for fut in as_completed(futures):
                m = futures[fut]
                try:
                    _, row = fut.result()
                    per_model_rows[m].append(row)
                    print(f"[OK] {m}")
                except Exception as e:
                    per_model_rows[m].append({
                        "Image": img.name, "Model": m, "Agent": "ERR",
                        "Goal": f"ERR: {e}",
                        "Waypoints": "", "Invalid points": "", "Segment intersect": ""
                    })
                    print(f"[ERR] {m} -> {e}")

    # Write per-model Excels (include profile in filename for clarity)
    for m in models:
        prof = MODEL_TO_PROFILE[m]
        safe = re.sub(r"[^A-Za-z0-9_.-]+","_", m)
        output_dir = Path.cwd() / "result_sheets"
        output_dir.mkdir(parents=True, exist_ok=True)
        out_xlsx = output_dir / f"results_{safe}_({prof}).xlsx"
        _write_model_excel(per_model_rows[m], out_xlsx)
        out_excels.append(out_xlsx)
        print(f"[OK] Wrote: {out_xlsx.name}")
    return out_excels

# ---------------- Waypoints accuracy (merged) -------------------
SEG_PAIR_RE = re.compile(r"\(\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*\)\s*-\s*\(\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*\)")
def _safe_literal_eval(s: Any):
    if s is None or (isinstance(s,float) and math.isnan(s)): return None
    if isinstance(s,(list,tuple,dict)): return s
    if isinstance(s,str):
        t=s.strip()
        if t=="" or t.lower() in {"none","nan"}: return None
        try: return ast.literal_eval(t)
        except Exception:
            if t.startswith("(") and t.endswith(")"):
                try: return ast.literal_eval(f"[{t}]")
                except Exception: return None
            return None
    return None
def _to_point_list(val: Any) -> List[Tuple[float,float]]:
    parsed = _safe_literal_eval(val)
    if parsed is None: return []
    pts=[]
    def _as_xy(p):
        if isinstance(p,(list,tuple)) and len(p)==2:
            try: return (float(p[0]), float(p[1]))
            except: return None
        return None
    if isinstance(parsed,(list,tuple)):
        if len(parsed)==2 and all(isinstance(c,(int,float)) for c in parsed):
            xy=_as_xy(parsed); 
            if xy: pts.append(xy)
        else:
            for it in parsed:
                xy=_as_xy(it)
                if xy: pts.append(xy)
    return pts
def _parse_segment_pairs(val: Any) -> List[Tuple[Tuple[float,float], Tuple[float,float]]]:
    if val is None or (isinstance(val,float) and math.isnan(val)): return []
    s=str(val); pairs=[]
    for m in SEG_PAIR_RE.finditer(s):
        x1,y1,x2,y2 = m.groups()
        try:
            a=(float(x1),float(y1)); b=(float(x2),float(y2))
            pairs.append((a,b))
        except: continue
    return pairs
def _scores_for_row(waypoints, invalid_pts, bad_segs):
    n_w=len(waypoints); n_i=len(invalid_pts); n_s=len(bad_segs)
    point_score = (n_w - n_i)/n_w if n_w>0 else np.nan
    n_seg = max(n_w-1, 0)
    segment_score = (n_seg - n_s)/n_seg if n_seg>0 else (np.nan if n_w==0 else 1.0)
    if math.isnan(point_score) and math.isnan(segment_score): combined=np.nan
    elif math.isnan(point_score): combined=segment_score
    elif math.isnan(segment_score): combined=point_score
    else: combined = 0.6*point_score + 0.4*segment_score
    return {
        "N_waypoints": n_w,
        "N_invalid_points": n_i,
        "N_bad_segments": n_s,
        "Point_Score": point_score,
        "Segment_Score": segment_score,
        "Combined_Accuracy": combined,
    }
def _process_accuracy_file(p: Path) -> pd.DataFrame:
    print(f"[ACC] {p.name}")
    df = pd.read_excel(p)
    # best-effort col resolution
    cols = { "".join(c.strip().lower().split()): c for c in df.columns }
    def col(name):
        key = "".join(name.strip().lower().split())
        return cols.get(key, name)
    rows=[]
    for _,r in df.iterrows():
        wps  = _to_point_list(r[col("Waypoints")])
        inv  = _to_point_list(r[col("Invalid points")])
        segs = _parse_segment_pairs(r[col("Segment intersect")])
        scores = _scores_for_row(wps, inv, segs)
        rows.append({
            "Image": r[col("Image")],
            "Model": r[col("Model")],
            **scores
        })
    return pd.DataFrame(rows)

def compute_waypoints_accuracy(child_files: List[Path], out_path: Path):
    summary=[]
    with pd.ExcelWriter(out_path, engine="xlsxwriter") as writer:
        for p in child_files:
            if not p.exists():
                print(f"[WARN] Missing file, skipping: {p.name}")
                continue
            details = _process_accuracy_file(p)
            if details.empty:
                print(f"[WARN] Empty: {p.name}")
                continue
            m_comb = details["Combined_Accuracy"].mean(skipna=True)
            m_pt   = details["Point_Score"].mean(skipna=True)
            m_seg  = details["Segment_Score"].mean(skipna=True)
            sheet = p.stem[:31]
            details.to_excel(writer, sheet_name=sheet, index=False)
            summary.append({
                "Model_File": p.name,
                "Mean_Combined_Accuracy": round(m_comb,4),
                "Mean_Point_Score": round(m_pt,4),
                "Mean_Segment_Score": round(m_seg,4),
                "Combined_Accuracy_%": round(100.0*m_comb,2),
                "Point_Score_%": round(100.0*m_pt,2),
                "Segment_Score_%": round(100.0*m_seg,2),
                "Images_Evaluated": len(details),
                "Total_Waypoints": int(details["N_waypoints"].sum()),
                "Total_Invalid_Points": int(details["N_invalid_points"].sum()),
                "Total_Bad_Segments": int(details["N_bad_segments"].sum()),
            })
        if summary:
            summ_df = pd.DataFrame(summary).sort_values("Mean_Combined_Accuracy", ascending=False)
            summ_df.insert(0, "Rank", range(1, len(summ_df)+1))
            summ_df.to_excel(writer, sheet_name="summary", index=False)
    print(f"[OK] Wrote waypoint accuracy: {out_path.name}")

# ------------------------------- Main -------------------------------
def main():
    args = _parse_args()
    img_dir = Path.cwd().parent / args.img_dir
    models = [m for m in args.models if m in MODEL_TO_ARN]
    if not models: raise ValueError("No valid models selected.")

    t0 = time.perf_counter()
    print(f"Running on {img_dir.resolve()} with models: {models}")

    # 1) Run inference + overlays → per-model Excel files
    result_files = run_pipeline(img_dir, models, args.threads, args.region)

    # 2) Waypoint accuracy workbook
    compute_waypoints_accuracy(result_files, Path.cwd() / "waypoints_accuracy.xlsx")

    print(f"\nTotal time: {(time.perf_counter()-t0)/60:.2f} min")

if __name__ == "__main__":
    main()
