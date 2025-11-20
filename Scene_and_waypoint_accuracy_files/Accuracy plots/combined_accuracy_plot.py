# scene_vs_waypoint_accuracy_plot.py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import textwrap

# (optional) register Times New Roman if present
for p in [
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf",
]:
    try:
        fm.fontManager.addfont(p)
    except Exception:
        pass

mpl.rcParams.update({
    "font.size": 36,
    "font.family": "Times New Roman",
    "xtick.labelsize": 22,
    "ytick.labelsize": 28,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    'legend.fontsize': 36,
})


# ---------------- data ----------------
vlm_models = ["GPT 5", "GPT 5 Low",  "GPT 4o","GPT 4o mini", "GPT 4", "Claude Opus 4.1",  "Claude Sonnet 3.5", "Claude 3 Haiku", "Claude 3 Opus", "Claude 3 Sonnet"]
scene_vlm  = [86, 83, 58, 40, 21, 91, 83, 6, 9, 8]          # Scene Interpretation (%)
way_vlm    = [100, 99, 87, 80,  89, 97, 96, 56, 78, 70]        # Waypoint Generation (%)

llm_models = ["GPT 5","GPT 4","GPT 3.5","Claude 3 Haiku"]
scene_llm  = [0, 0, 0, 0]                     # (no scene interp for LLMs)
way_llm    = [81, 49, 40, 38]

models = vlm_models + llm_models
scene  = scene_vlm + scene_llm
way    = way_vlm + way_llm

# --------- helpers ----------
def wrap_labels(labels, max_chars=10):
    out = []
    for s in labels:
        out.append("\n".join(textwrap.wrap(s, width=max_chars, break_long_words=False, break_on_hyphens=False)) or s)
    return out

def add_vals(ax, rects):
    for r in rects:
        h = r.get_height()
        if h is None: 
            continue
        ax.text(r.get_x() + r.get_width()/2, h + 1, f"{int(h)}",
                ha="center", va="bottom", fontsize=16)

wrapped = wrap_labels(models, max_chars=10)

# ---------------- plot ----------------
fig, ax = plt.subplots(figsize=(20, 8), dpi=300)
x = np.arange(len(models))
w = 0.35

# scene accuracy only for VLMs
bars_scene = ax.bar(x[:len(vlm_models)] - w/2, scene[:len(vlm_models)], width=w, color="#4a90e2", label="Scene Interpretation Accuracy (%)")
# bars_scene = ax.bar(x - w/2, scene, width=w, color="#4a90e2", label="Scene Interpretation Accuracy (%)")

# bars_way   = ax.bar(x + w/2, way,   width=w, color="#ff6b6b", label="Waypoint Generation Accuracy (%)")
# waypoint accuracy for VLM models at +w/2, LLM models at x (no offset)
bars_way_vlm = ax.bar(x[:len(vlm_models)] + w/2,
                        way[:len(vlm_models)], width=w, color="#ff6b6b", label="Waypoint Generation Accuracy (%)")

bars_way_llm = ax.bar(x[len(vlm_models):],
                        way[len(vlm_models):], width=w, color="#ff6b6b")

ax.set_ylabel("Accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(wrapped)
for lbl in ax.get_xticklabels():
    lbl.set_multialignment("center")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.3)

# add_vals(ax, bars_scene)
# add_vals(ax, bars_way)

# legend (top center)
leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=28)

# group labels at bottom
def add_group_label(ax, left_idx, right_idx, text):
    x_left = left_idx - 0.6
    x_right = right_idx + 0.6
    x_mid = (x_left + x_right) / 2
    ax.annotate(text, xy=(x_mid, -0.18), xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize=22)

ax.axvline(x=len(vlm_models)- 0.4, color='0.5', linestyle="--", linewidth=2)
ax.axvline(x= 5- 0.5, color='0.8', linestyle="--", linewidth=2)
ax.axvline(x= len(models)- 1.5, color='0.8', linestyle="--", linewidth=2)
# add_group_label(ax, 0, len(vlm_models)-1, "VLM Model")
# add_group_label(ax, len(vlm_models), len(models)-1, "LLM Model")
ax.set_xlim(-0.5, len(models) - 0.5)

plt.subplots_adjust(bottom=0.28, top=0.85)
fig.tight_layout()
plt.savefig("scene_vs_waypoint_accuracy.png", dpi=300, bbox_inches="tight")
plt.savefig("scene_vs_waypoint_accuracy.pdf", bbox_inches="tight")
# plt.show()