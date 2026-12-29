# Writes the CropBench flow chart: python docs/make_cropbench_changes.py docs/cropbench_changes.svg
# Same reading as Figure 6 of the WOFOSTGym paper (arXiv 2502.19308): boxes are processes, ovals are
# inputs and outputs, touching boxes act as one group, shading marks what was added to WOFOST.
import sys
from html import escape

W, H, TOP = 1500, 700, 50
WOFOST, GYM, OURS = "#ffffff", "#dcefb5", "#76b900"  # original, ported from WOFOSTGym, new in CropBench
INK, LEAF, STEM, ROOT, YIELD = "#000000", "#b85450", "#5b82b8", "#c98f00", "#8c659c"
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {TOP} {W} {H}" width="{W}" height="{H}" font-family="NVIDIA Sans, Arial, Helvetica, sans-serif">', "<defs>"]
for c in (INK, LEAF, STEM, ROOT, YIELD):
    out.append(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 L2.5,5 z" fill="{c}"/></marker>')
out.append(f'</defs><rect y="{TOP}" width="{W}" height="{H}" fill="#ffffff"/>')
shapes = []  # drawn after the lines


def text(cx, cy, label, size=16, anchor="middle", weight=400):
    lines = label.split("\n")
    for i, s in enumerate(lines):
        y = cy + (i - (len(lines) - 1) / 2) * (size + 3) + size * 0.35
        shapes.append(f'<text x="{cx}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')


def box(x, y, label, fill=WOFOST, w=105, h=60):
    shapes.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="#000" stroke-width="1.6"/>')
    text(x + w / 2, y + h / 2, label)


def oval(cx, cy, label, fill=WOFOST, w=130, h=46):
    shapes.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{w / 2}" ry="{h / 2}" fill="{fill}" stroke="#000" stroke-width="1.6"/>')
    text(cx, cy, label)


def line(points, color=INK, head=True):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    mark = f' marker-end="url(#a{color[1:]})"' if head else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"{mark}/>')


# scenario and agent
box(40, 95, "Scenario:\ncrop, region,\nyear, prices", OURS, w=115, h=76)
box(40, 290, "Agent", OURS, w=115, h=60)
line([(97, 171), (97, 290)])

# inputs: weather comes from the scenario, actions from the agent
sun, temp, sow, harvest, irr, fert, rain = 100, 160, 230, 290, 370, 455, 525
for y, name, fill in ((sun, "Sunlight", WOFOST), (temp, "Temperature", WOFOST), (sow, "Sowing", GYM), (harvest, "Harvest", GYM),
                      (irr, "Irrigation", GYM), (fert, "Fertilizer", GYM), (rain, "Rainfall", WOFOST)):
    oval(265, y, name, fill)
line([(155, 130), (177, 130)], head=False)
for y in (sun, temp):
    line([(177, 130), (177, y), (200, y)])
line([(40, 133), (18, 133), (18, rain), (200, rain)])
line([(155, 320), (177, 320)], head=False)
for y in (sow, harvest, irr, fert):
    line([(177, 320), (177, y), (200, y)])

# development
box(380, 200, "Development\nStage", w=120)
box(380, 260, "Crop Ends by\nMaturity", OURS, w=120)
line([(330, temp), (440, temp), (440, 200)])
line([(330, sow), (380, sow)])
line([(330, harvest), (380, harvest)])

# soil water, soil N
box(380, 340, "Surface\nWater Runoff", w=120)
box(500, 340, "Soil Water", w=120)
box(380, 430, "Surface\nN Runoff", GYM, w=100)
box(480, 430, "N on\nSurface", GYM, w=100)
box(580, 430, "Soil N,\nup to a cap", GYM, w=100)
line([(330, irr), (380, irr)])
line([(330, fert), (380, fert)])
line([(330, rain), (354, rain), (354, 387), (380, 387)])
line([(430, 400), (430, 430)])

# stress, photosynthesis, partitioning
box(745, 340, "Water Stress", w=120)
box(745, 400, "N Stress", w=120)
line([(620, 370), (745, 370)])
line([(680, 445), (745, 445)])
box(560, 80, "Photosynthesis", w=125)
line([(330, sun), (560, sun)])
line([(440, temp), (520, temp), (520, 122), (560, 122)])
line([(745, 415), (714, 415), (714, 122), (685, 122)])
line([(765, 340), (765, 310), (714, 310)], head=False)
shapes.append('<path d="M735,230 L757,200 L853,200 L875,230 L853,260 L757,260 z" fill="#ffffff" stroke="#000" stroke-width="1.6"/>')
text(805, 230, "Partitioning")
line([(685, 98), (805, 98), (805, 200)])
line([(500, 230), (735, 230)])
line([(805, 340), (805, 260)])

# organs: growth and death of each, then what is alive
X, D = 922, 108
rows = ((75, "Stems", STEM, ["Death of\nStems, Age"]), (150, "Roots", ROOT, ["Death of\nRoots, Age"]), (225, "Yield", YIELD, []),
        (300, "Leaves", LEAF, ["Death,\nWater Stress", "Death,\nSelf-Shading", "Death, Age\nand N Stress"]))
starts = ((858, 207), (868, 220), (875, 230), (864, 245))
for (y, organ, color, deaths), start in zip(rows, starts):
    box(X, y, f"Growth of\n{organ}", w=D)
    for i, name in enumerate(deaths):
        box(X + D * (i + 1), y, name, w=D)
    line([start, (X, y + 30)], color)
    line([(X + D * (len(deaths) + 1), y + 30), (1380, y + 30)], color)
    oval(1430, y + 30, organ, w=100)
line([(865, 380), (X + 1.5 * D, 380), (X + 1.5 * D, 360)])
line([(865, 430), (X + 3.5 * D, 430), (X + 3.5 * D, 360)])

# reward, back to the agent
R, G = 575, 125
box(700, R, "N Runoff\nPenalty", GYM, w=G)
box(700 + G, R, "N Limit\nPenalty", GYM, w=G)
box(700 + 2 * G, R, "Cost of Water\nand N", OURS, w=G)
box(700 + 3 * G, R, "Yield Value", OURS, w=G)
line([(1480, 255), (1490, 255), (1490, R + 30), (700 + 4 * G, R + 30)], YIELD)
line([(430, 490), (430, 540), (762, 540), (762, R)])
oval(560, R + 30, "Weekly Reward", OURS, w=150)
line([(700, R + 30), (635, R + 30)])
line([(485, R + 30), (97, R + 30), (97, 350)])
text(290, R + 45, "with crop, soil and weather state", 14)
box(490, 670, "Score Against\nDoing Nothing", OURS, w=140)
line([(560, R + 53), (560, 670)])

# key
for x, fill, label in ((700, WOFOST, "WOFOST 8.1"), (850, GYM, "Ported from WOFOSTGym"), (1090, OURS, "New in CropBench")):
    shapes.append(f'<rect x="{x}" y="689" width="30" height="22" rx="5" fill="{fill}" stroke="#000" stroke-width="1.4"/>')
    text(x + 39, 700, label, 15, "start")

out += shapes + ["</svg>"]
open(sys.argv[1], "w").write("\n".join(out))
