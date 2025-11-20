#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
All-in-one GPT pipeline:
1) OpenAI VLM call (GPT-5, GPT-4o, GPT-4o-mini) → scene JSON + waypoints.
   - GPT-5 reasoning effort selectable: --effort {low,medium} (default: medium).
2) Per-model outputs:
   - Excel with Agent/Goal/Obstacles/Waypoints/Violations
   - Overlay PNGs (good = blue, invalid/blocked = red)
3) Waypoint accuracy workbook across the generated Excels → waypoints_accuracy.xlsx

"""
"""
Command to execute: 
python waypoint_accuracy_gpt.py --img-dir new_minor_grid_off --effort low --threads 5
# or (default medium):
python waypoint_accuracy_gpt.py --img-dir new_minor_grid_off --threads 5
"""

import os, re, ast, math, json, base64, time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
from openai import OpenAI

# ----------------------------- CLI -----------------------------
import argparse
def _parse_args():
    ap = argparse.ArgumentParser(description="GPT scene extraction + overlays + waypoint accuracy (one shot).")
    ap.add_argument("--img-dir", type=str, default="new_minor_grid_off", help="Folder with .png images")
    ap.add_argument("--threads", type=int, default=5, help="Max parallel images")
    ap.add_argument("--effort", type=str, choices=["low","medium"], default="medium",
                    help="GPT-5 reasoning effort")
    ap.add_argument(
        "--models",
        nargs="*",
        default=["gpt-5","gpt-4o","gpt-4o-mini","gpt-4-turbo-2024-04-09"],
        help="Subset to run from: gpt-5, gpt-4o, gpt-4o-mini, gpt-4-turbo-2024-04-09"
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
SELF-AUDIT (SILENT)
• Verify every coordinate ∈ {0.0,0.5,…,10.0} and within [0,10].
• Rectangles: exactly 2 unique x’s and 2 unique y’s; CCW vertices starting at bottom-left.
• Waypoints: ≥10, spacing ≤1.0, all in set above; no waypoint inside obstacles; no segment intersects any obstacle edge; keep ≥0.3 margin.

FINAL OUTPUT
Return ONLY this compact JSON between markers:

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
- Agent is a BLUE dot; goal is a GREEN star. Gridlines at integer coordinates.
- Origin (0,0) bottom-left; y increases upward.

Return ONLY the final JSON with agent, goal, obstacles, AND waypoints (polyline).
All coords must be from S = [0.0,0.5,1.0,...,9.5,10.0] and within [0,10].
Start obstacle vertices at the bottom-left and order CCW. Snap inward if needed.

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
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i+1])
    raise ValueError("Unclosed JSON object in model response.")

# ---------------- Geometry + normalization ----------------------
def _snap05(x: float) -> float: return round(float(x) * 2.0) / 2.0

def _signed_area(vertices: List[List[float]]) -> float:
    area = 0.0
    for i in range(len(vertices)):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % len(vertices)]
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

# --- waypoint helpers & violations ---
def _dist(a, b): return math.hypot(a[0]-b[0], a[1]-b[1])

def _point_on_edge(pt, poly):
    x, y = pt
    def on_seg(p,q,r):
        return (min(p[0],r[0]) - 1e-9 <= q[0] <= max(p[0],r[0]) + 1e-9 and
                min(p[1],r[1]) - 1e-9 <= q[1] <= max(p[1],r[1]) + 1e-9 and
                abs((q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])) < 1e-9)
    for i in range(len(poly)):
        a = poly[i]; b = poly[(i+1) % len(poly)]
        if on_seg(a, (x,y), b): return True
    return False

def _point_in_poly_strict(pt, poly):
    x, y = pt
    inside = False
    for i in range(len(poly)):
        x1,y1 = poly[i]; x2,y2 = poly[(i+1)%len(poly)]
        if ((y1 > y) != (y2 > y)) and (x < (x2-x1)*(y-y1)/(y2-y1+1e-12) + x1):
            inside = not inside
    return inside

def _seg_intersect(a,b,c,d):
    def orient(p,q,r): return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    def on_seg(p,q,r):
        return (min(p[0],r[0]) - 1e-9 <= q[0] <= max(p[0],r[0]) + 1e-9 and
                min(p[1],r[1]) - 1e-9 <= q[1] <= max(p[1],r[1]) + 1e-9)
    o1=orient(a,b,c); o2=orient(a,b,d); o3=orient(c,d,a); o4=orient(c,d,b)
    if (o1*o2 < 0) and (o3*o4 < 0): return True
    if abs(o1)<1e-9 and on_seg(a,c,b): return True
    if abs(o2)<1e-9 and on_seg(a,d,b): return True
    if abs(o3)<1e-9 and on_seg(c,a,d): return True
    if abs(o4)<1e-9 and on_seg(c,b,d): return True
    return False

def _poly_edges(poly): return [(poly[i], poly[(i+1)%len(poly)]) for i in range(len(poly))]

def _validate_and_normalize_scene(scene: dict) -> dict:
    if not isinstance(scene, dict): raise ValueError("Scene must be a JSON object.")
    for k in ("agent","goal","obstacles"): 
        if k not in scene: raise ValueError(f"Missing key: {k}")

    def _xy(v): return isinstance(v,(list,tuple)) and len(v)==2 and all(isinstance(x,(int,float)) for x in v)

    if not _xy(scene["agent"]) or not _xy(scene["goal"]):
        raise ValueError("agent/goal must be [x,y] numbers.")

    ax, ay = _snap05(scene["agent"][0]), _snap05(scene["agent"][1])
    gx, gy = _snap05(scene["goal"][0]),  _snap05(scene["goal"][1])
    for name,(x,y) in (("agent",(ax,ay)),("goal",(gx,gy))):
        if not (0.0<=x<=10.0 and 0.0<=y<=10.0): raise ValueError(f"{name} out of bounds: {[x,y]}")

    if not isinstance(scene["obstacles"], list): raise ValueError("obstacles must be a list.")

    norm_obs=[]
    for i,ob in enumerate(scene["obstacles"], start=1):
        if not isinstance(ob, dict): raise ValueError(f"obstacle #{i} must be an object.")
        oid = ob.get("id", f"obs_{i}")
        verts = ob.get("vertices")
        if not (isinstance(verts, list) and len(verts) >= 3): raise ValueError(f"{oid} must have >=3 vertices.")
        snap=[]
        for v in verts:
            if not _xy(v): raise ValueError(f"{oid} bad vertex: {v}")
            x,y = _snap05(v[0]), _snap05(v[1])
            if not (0.0<=x<=10.0 and 0.0<=y<=10.0): raise ValueError(f"{oid} vertex OOB: {[x,y]}")
            snap.append([x,y])
        snap = _ensure_ccw_and_bottom_left(snap)
        norm_obs.append({"id":str(oid),"vertices":snap})

    result={"agent":[ax,ay], "goal":[gx,gy], "obstacles":norm_obs}

    # keep provided waypoints (snap + bound check only)
    wps = scene.get("waypoints", [])
    snapped=[]
    if isinstance(wps, list):
        for w in wps:
            if _xy(w):
                x,y=_snap05(w[0]), _snap05(w[1])
                if 0.0<=x<=10.0 and 0.0<=y<=10.0: snapped.append([x,y])
    result["waypoints"]=snapped
    return result

def _invalid_points_and_segments(scene: Dict):
    obstacles = scene.get("obstacles", [])
    wps = scene.get("waypoints", []) or []
    goal = tuple(scene["goal"]); agent = tuple(scene["agent"])

    def _grazes_from_endpoint(ep, other, poly):
        ex,ey = ep; ox,oy = other
        dx,dy = (ox-ex, oy-ey); norm = math.hypot(dx,dy) or 1.0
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

    invalid_points=[p for p in wps if point_invalid(p)]

    def seg_hits_obstacles_with_endpoint_allowance(p,q):
        p=tuple(p); q=tuple(q)
        for ob in obstacles:
            poly = ob["vertices"]
            hit=False
            for e0,e1 in _poly_edges(poly):
                if _seg_intersect(p,q,e0,e1): hit=True; break
            if not hit: continue
            if q==goal and _point_on_edge(q, poly):
                if not _point_in_poly_strict(p, poly) and not _grazes_from_endpoint(q, p, poly): continue
            if p==agent and _point_on_edge(p, poly):
                if not _point_in_poly_strict(q, poly) and not _grazes_from_endpoint(p, q, poly): continue
            return True
        return False

    bad_segments=[]
    for i in range(len(wps)-1):
        p,q=wps[i], wps[i+1]
        if seg_hits_obstacles_with_endpoint_allowance(p,q):
            bad_segments.append((p,q))
    return invalid_points, bad_segments

# -------------------- OpenAI calls (multi-model) -------------------
def _call_openai(image_path: str, model: str, gpt5_effort: str) -> dict:
    b64, mime = _encode_image_b64(image_path)
    prompt = _make_prompt()
    try:
        if model == "gpt-5":
            r = client.responses.create(
                model="gpt-5",
                reasoning={"effort": gpt5_effort},  # low or medium
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"}
                    ]
                }],
            )
            text = getattr(r, "output_text", None)
            if not text:
                parts=[]
                for item in getattr(r, "output", []) or []:
                    for c in getattr(item, "content", []) or []:
                        if getattr(c, "type", "") in ("output_text","text"):
                            parts.append(getattr(c, "text", ""))
                text = "".join(parts).strip()
        else:
            # Treat 4o, 4o-mini, 4-turbo the same (Chat Completions)
            r = client.chat.completions.create(
                model=model,
                messages=[{"role":"user","content":[
                    {"type":"text","text":prompt},
                    {"type":"image_url","image_url":{"url":f"data:{mime};base64,{b64}"}}
                ]}],
                max_tokens=900, temperature=0.0,
            )
            text = r.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"OpenAI API error: {e}")

    raw = _extract_json_from_text(text)
    return _validate_and_normalize_scene(raw)

def extract_scene_from_image(image_path: str, model: str, gpt5_effort: str) -> dict:
    valid_models = ("gpt-5","gpt-4o","gpt-4o-mini","gpt-4-turbo-2024-04-09")
    if model not in valid_models:
        raise ValueError(f"model must be one of: {valid_models}")
    return _call_openai(image_path, model=model, gpt5_effort=gpt5_effort)

# ------------------- Excel & overlay helpers -------------------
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
                    idx = int(k.replace("Obstacle","")); max_obs=max(max_obs, idx)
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
matplotlib.use("Agg")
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
            p,q=wps[i], wps[i+1]
            is_bad = (tuple(p),tuple(q)) in bad_set
            ax.plot([p[0],q[0]],[p[1],q[1]], linewidth=2, color=("red" if is_bad else "tab:blue"), zorder=2)
        bad_pts = {tuple(p) for p in invalid_points}
        gx,gy,bx,by = [],[],[],[]
        for p in wps:
            (bx if tuple(p) in bad_pts else gx).append(p[0])
            (by if tuple(p) in bad_pts else gy).append(p[1])
        if gx: ax.scatter(gx,gy,s=14,color="tab:blue",zorder=3)
        if bx: ax.scatter(bx,by,s=16,color="red",zorder=4,label="invalid wp/segment")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

# ---------------------- Batch runner (main) ----------------------
def _run_one(img: Path, model: str, gpt5_effort: str, out_overlay_dir: Path) -> Dict:
    scene = extract_scene_from_image(str(img), model=model, gpt5_effort=gpt5_effort)
    invalid_points, bad_segments = _invalid_points_and_segments(scene)
    row = {
        "Image": img.name,
        "Model": model,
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
    return row

def run_pipeline(img_dir: Path, models: List[str], threads: int, gpt5_effort: str) -> List[Path]:
    if not img_dir.exists(): raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")
    images = sorted(img_dir.glob("*.png"))
    if not images: raise FileNotFoundError(f"No PNG images in {img_dir.resolve()}")

    per_model_rows: Dict[str, List[Dict]] = {m: [] for m in models}
    out_excels: List[Path] = []

    for m in models:
        print(f"\n[{m}] processing {len(images)} images with concurrency={threads}")
        with ThreadPoolExecutor(max_workers=threads) as pool:
            overlay_dir = Path.cwd() / f"overlays_{m}"
            overlay_dir.mkdir(parents=True, exist_ok=True)

            futures = {pool.submit(_run_one, img, m, gpt5_effort, overlay_dir): img for img in images}
            for fut in as_completed(futures):
                img = futures[fut]
                try:
                    row = fut.result()
                    per_model_rows[m].append(row)
                    print(f"[OK] {img.name}")
                except Exception as e:
                    per_model_rows[m].append({
                        "Image": img.name, "Model": m, "Agent": "ERR",
                        "Goal": f"ERR: {e}",
                        "Waypoints": "", "Invalid points": "", "Segment intersect": ""
                    })
                    print(f"[ERR] {img.name} -> {e}")

        safe = re.sub(r"[^A-Za-z0-9_.-]+","_", m)

        output_dir = Path.cwd() / "Model_result_sheets"
        output_dir.mkdir(parents=True, exist_ok=True)

        out_xlsx = output_dir / f"results_{safe}.xlsx"
        _write_model_excel(per_model_rows[m], out_xlsx)


        # out_xlsx = img_dir / f"results_gpt_{safe}.xlsx"
        # _write_model_excel(per_model_rows[m], out_xlsx)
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
    cols = {"".join(c.strip().lower().split()): c for c in df.columns}
    def col(name): return cols.get("".join(name.strip().lower().split()), name)
    rows=[]
    for _,r in df.iterrows():
        wps  = _to_point_list(r[col("Waypoints")])
        inv  = _to_point_list(r[col("Invalid points")])
        segs = _parse_segment_pairs(r[col("Segment intersect")])
        scores = _scores_for_row(wps, inv, segs)
        rows.append({"Image": r[col("Image")], "Model": r[col("Model")], **scores})
    return pd.DataFrame(rows)

def compute_waypoints_accuracy(child_files: List[Path], out_path: Path):
    summary=[]
    with pd.ExcelWriter(out_path, engine="xlsxwriter") as writer:
        for p in child_files:
            if not p.exists():
                print(f"[WARN] Missing: {p.name}"); continue
            details = _process_accuracy_file(p)
            if details.empty:
                print(f"[WARN] Empty: {p.name}"); continue
            m_comb = details["Combined_Accuracy"].mean(skipna=True)
            m_pt   = details["Point_Score"].mean(skipna=True)
            m_seg  = details["Segment_Score"].mean(skipna=True)
            details.to_excel(writer, sheet_name=p.stem[:31], index=False)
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
            pd.DataFrame(summary).sort_values("Mean_Combined_Accuracy", ascending=False) \
              .assign(Rank=lambda d: range(1, len(d)+1)) \
              .to_excel(writer, sheet_name="summary", index=False)
    print(f"[OK] Wrote waypoint accuracy: {out_path.name}")

# ------------------------------- Main -------------------------------
def main():
    args = _parse_args()
    img_dir = Path.cwd().parent / args.img_dir
    models = [m for m in args.models if m in ("gpt-5","gpt-4o","gpt-4o-mini","gpt-4-turbo-2024-04-09")]
    if not models:
        raise ValueError("No valid models selected.")
    gpt5_effort = args.effort  # "low" or "medium"

    print(f"Running on {img_dir.resolve()} with models: {models} | GPT-5 effort: {gpt5_effort}")
    t0 = time.perf_counter()
    result_files = run_pipeline(img_dir, models, args.threads, gpt5_effort)
    compute_waypoints_accuracy(result_files, Path.cwd() / "waypoints_accuracy.xlsx")

    print(f"\nTotal time: {(time.perf_counter()-t0)/60:.2f} min")

if __name__ == "__main__":
    main()