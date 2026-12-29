# Writes CropBench/docs/cropbench_changes.svg: before/after flow graph across WOFOST, WOFOSTGym, CropBench.
import sys
from html import escape

GREEN, DKGREEN, LTGREEN = "#76B900", "#3f6a00", "#eef5dc"
PW, GAP, M = 700, 60, 20
W, H = M * 2 + PW * 2 + GAP, 580
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="NVIDIA Sans, Arial, Helvetica, sans-serif">',
       '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4d4d4d"/></marker></defs>',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/><rect width="{W}" height="6" fill="{GREEN}"/>']


def text(x, y, s, size=13, weight=400, fill="#4d4d4d", anchor="middle", extra=""):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{escape(s)}</text>')


def box(x, y, w, h, title, lines, changed=False, dark=False):
    if dark:
        fill, stroke = (GREEN, GREEN) if changed else ("#d9d9d9", "#d9d9d9")
    else:
        fill, stroke = (LTGREEN, GREEN) if changed else ("#ffffff", "#bdbdbd")
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}" stroke="{stroke}" stroke-width="{2.5 if changed else 1.5}"/>')
    cx = x + w / 2
    n = 1 + len(lines)
    y0 = y + h / 2 - (n - 1) * 10 + 5
    text(cx, y0, title, 16, 700, "#000")
    for i, ln in enumerate(lines):
        new = ln[:1] in "+&"
        ln = ln[1:].lstrip() if ln.startswith("&") else ln
        text(cx, y0 + 21 * (i + 1), ln, 13, 700 if new else 400, ("#000" if dark else DKGREEN) if new else ("#1a1a1a" if dark else "#4d4d4d"))


def arrow(d, label=None, lx=0, ly=0, anchor="start"):
    out.append(f'<path d="{d}" stroke="#4d4d4d" stroke-width="2" fill="none" marker-end="url(#ah)"/>')
    if label:
        text(lx, ly, label, 12, 400, "#6b6b6b", anchor, 'font-style="italic"')


def layer(x, y, w, h, name, role):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#f5f5f5" stroke="#e0e0e0"/>')
    text(x + 14, y + 20, name.upper(), 12, 700, "#000", "start", 'letter-spacing="0.8"')
    text(x + 130, y + 20, role, 12, 400, "#6b6b6b", "start")


PANELS = {
    "a": dict(title="Before", scen=["Wheat NL 2016/17"], agent=["Standard practice,", "search, LLM"], score=["Season profit"],
              cal=["Winter wheat (NL)"], env=["Weekly actions;", "grows until harvest"], reward=["Yield × price", "− N and water cost"],
              mods=[("Weather", ["NASA POWER"]), ("Crop", ["Phenology, growth"]), ("Soil water", ["Classic balance"]), ("Soil N", ["Mineral N balance"])],
              changed=set()),
    "b": dict(title="After (our changes in green)", scen=["+ 9 scenarios:", "& 5 crops, 6 sites"], agent=["+ Do nothing, practice", "& per crop, LLM prompt"],
              score=["Season profit", "+ vs doing nothing"],
              cal=["+ Maize, soybean, millet,", "& potato, wheat (KS)"], env=["Weekly actions;", "+ ends at maturity"], reward=["Yield × price − costs", "+ N limit, runoff penalty"],
              mods=[("Weather", ["NASA POWER"]), ("Crop", ["Phenology, growth"]), ("Soil water", ["+ Reports runoff"]), ("Soil N", ["+ Surface N pool", "& and runoff"])],
              changed={"scen", "agent", "score", "cal", "env", "reward", "Soil water", "Soil N"}),
}

for i, (letter, p) in enumerate(PANELS.items()):
    x0 = M + i * (PW + GAP)
    text(x0, 48, letter, 26, 700, "#000", "start")
    text(x0 + 26, 48, p["title"], 17, 400, "#4d4d4d", "start")
    c = p["changed"]
    cw, cx = 195, [x0 + 20, x0 + 252, x0 + 485]
    mid = [x + cw / 2 for x in cx]
    # CropBench
    layer(x0, 70, PW, 130, "CropBench", "scenarios, agents, scoring")
    box(cx[0], 102, cw, 84, "Scenario", p["scen"], "scen" in c)
    box(cx[1], 102, cw, 84, "Agent", p["agent"], "agent" in c)
    box(cx[2], 102, cw, 84, "Score", p["score"], "score" in c)
    # WOFOSTGym
    layer(x0, 225, PW, 130, "WOFOSTGym", "gym interface to WOFOST")
    box(cx[0], 257, cw, 84, "Crop calendars", p["cal"], "cal" in c)
    box(cx[1], 257, cw, 84, "Env step", p["env"], "env" in c, dark=True)
    box(cx[2], 257, cw, 84, "Reward", p["reward"], "reward" in c)
    # WOFOST
    layer(x0, 380, PW, 130, "WOFOST 8.1", "crop and soil model, batched PyTorch")
    mw = 155
    for j, (name, lines) in enumerate(p["mods"]):
        box(x0 + 20 + j * (mw + 15), 412, mw, 84, name, lines, name in c)
    # flow
    arrow(f"M{cx[0] + cw},144 H{cx[1] - 4}")
    arrow(f"M{cx[0] + cw},299 H{cx[1] - 4}")
    arrow(f"M{mid[1]},186 V253", "weekly action", mid[1] + 8, 222)
    arrow(f"M{mid[1]},341 V376", "7 days", mid[1] + 8, 363)
    arrow(f"M{mid[2]},380 V345", "crop and soil states", mid[2] - 8, 367, "end")
    arrow(f"M{mid[2]},257 V190", "weekly reward", mid[2] - 8, 228, "end")

text(M, H - 22, "Each layer builds on the one below it: WOFOST models the crop and soil, WOFOSTGym wraps it as a gym env, CropBench adds scenarios, agents and scoring.", 13, 400, "#4d4d4d", "start")
out.append("</svg>")
open(sys.argv[1], "w").write("\n".join(out))
