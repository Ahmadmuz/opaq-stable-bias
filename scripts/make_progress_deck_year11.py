#!/usr/bin/env python3
"""Build the Year 11 progress deck as a real PowerPoint file.

Output: out/progress_deck_year11.pptx (18 slides, 16:9, speaker notes).
Needs: python-pptx.

The text and numbers match the cloud slides artifact
"Can the OpAQ designs detect a stable bias? - Year 11 progress" and the
project outputs (partb_results.csv, model_race*.csv, model_race_cat_tune.csv,
model_race_blend.csv, model_race_blend2.csv, model_race_stack.csv).

Run from the project root:

    python3 scripts/make_progress_deck_year11.py
"""

import csv
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "progress_deck_year11.pptx"

INK = RGBColor(0x1A, 0x1A, 0x1D)
SOFT = RGBColor(0x5C, 0x5C, 0x66)
ACCENT = RGBColor(0x5E, 0x77, 0x4E)
ACCENT_DARK = RGBColor(0x3F, 0x52, 0x34)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xE5, 0xE9, 0xE3)
ROW_TINT = RGBColor(0xF1, 0xF3, 0xEF)
GRID = RGBColor(0xD9, 0xDD, 0xD5)

HEAD_FONT = "Arial Rounded MT Bold"
BODY_FONT = "Arial"
FOOTER = "Can the OpAQ designs detect a stable bias?  ·  Year 11 progress  ·  22 Dec 2026"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
MINUS = "\u2212"


# ------------------------------------------------------------------ numbers
def f3(v, sign=False):
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    return re.sub(r"^([+\-]?)0\.", lambda m: m.group(1).replace("-", MINUS) + ".",
                  s).replace("-", MINUS)


def toks(v, lo=None, hi=None, sign=False):
    if lo is None:
        return f3(v, sign)
    return f"{f3(v, sign)} [{f3(lo, sign)}, {f3(hi, sign)}]"


def load_rows(name):
    with open(ROOT / "out" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numbers():
    """Every number on the slides, read from the output files."""
    n = {}
    partb = load_rows("partb_results.csv")
    p = next(r for r in partb if r["subset"] == "all" and r["score"] == "score")
    n["simple"] = float(p["auc"])
    n["simple_ci"] = (float(p["ci_low"]), float(p["ci_high"]))
    n["simple_gap"] = (float(p["auc_minus_one_item"]), float(p["diff_low"]), float(p["diff_high"]))

    race = {r["model"]: r for r in load_rows("model_race.csv")}
    n["one"] = float(race["one earlier answer"]["auc"])
    nn8 = race["small neural net (8 hidden units)"]
    n["nn8"] = float(nn8["auc"])
    n["nn8_ci"] = (float(nn8["ci_low"]), float(nn8["ci_high"]))

    gbdt = {r["model"]: r for r in load_rows("model_race_gbdt.csv")}
    cat = gbdt["CatBoost, depth 4"]
    n["cat"] = float(cat["auc"])
    n["cat_ci"] = (float(cat["ci_low"]), float(cat["ci_high"]))

    tune = load_rows("model_race_nn_tune.csv")
    net = next(r for r in tune if r["model"] == "neural net, 128 units, 600 steps")
    n["net"] = float(net["auc"])
    n["net_ci"] = (float(net["ci_low"]), float(net["ci_high"]))
    n["net_gap_cat"] = (float(net["auc_minus_cat"]), float(net["diff_cat_low"]),
                        float(net["diff_cat_high"]))

    ct = load_rows("model_race_cat_tune.csv")
    ctm = [r for r in ct if r["kind"] == "model"]
    n["ct_count"] = len(ctm)
    n["ct_pass_ref"] = sum(1 for r in ctm if r["passes_rule_ref"] == "yes")
    n["ct_pass_simple"] = sum(1 for r in ctm if r["passes_rule_simple"] == "yes")
    n["ct_min"] = min(float(r["auc"]) for r in ctm)
    best = max(ctm, key=lambda r: float(r["auc"]))
    n["ct_best"] = best["setting"]
    n["ct_best_auc"] = float(best["auc"])
    n["ct_best_ref"] = (float(best["auc_minus_ref"]), float(best["ref_low"]),
                        float(best["ref_high"]))
    n["ct_best_ci"] = (float(best["ci_low"]), float(best["ci_high"]))
    ctr = next(r for r in ct if r["kind"] == "reference")
    n["ct_ref"] = float(ctr["auc"])

    blm = []
    for fn in ("model_race_blend.csv", "model_race_blend2.csv"):
        blm += [r for r in load_rows(fn) if r["kind"] == "model"]
    n["bl_count"] = len(blm)
    n["bl_pass_ref"] = sum(1 for r in blm if r["passes_rule_ref"] == "yes")
    n["bl_pass_net"] = sum(1 for r in blm if r["passes_rule_net"] == "yes")
    n["bl_pass_net_names"] = [r["model"].split()[0] for r in blm
                              if r["passes_rule_net"] == "yes"]
    bb = max(blm, key=lambda r: float(r["auc"]))
    n["bl_best"] = bb["model"]
    n["bl_best_short"] = re.sub(r"^[BC]\d+\s+", "", bb["model"])
    n["bl_tag"] = bb["model"].split()[0]
    n["bl_auc"] = float(bb["auc"])
    n["bl_ci"] = (float(bb["ci_low"]), float(bb["ci_high"]))
    n["bl_ref"] = (float(bb["auc_minus_ref"]), float(bb["ref_low"]), float(bb["ref_high"]))
    n["bl_net"] = (float(bb["auc_minus_net"]), float(bb["net_low"]), float(bb["net_high"]))
    n["bl_all"] = [(r["model"].split()[0], float(r["auc"])) for r in blm]
    n["seed_auc"] = next(float(r["auc"]) for r in blm if r["model"].startswith("B1 "))
    assert n["bl_count"] == 10 and n["bl_tag"] == "C3", (n["bl_count"], n["bl_tag"])

    st = load_rows("model_race_stack.csv")
    stm = [r for r in st if r["kind"] == "model"]
    n["st_count"] = len(stm)
    n["st_pass_ref"] = sum(1 for r in stm if r["passes_rule_ref"] == "yes")
    n["st_pass_net"] = sum(1 for r in stm if r["passes_rule_net"] == "yes")
    sbest = next((r for r in stm if r["passes_rule_ref"] == "yes"),
                 max(stm, key=lambda r: float(r["auc"])))
    n["st_tag"] = sbest["model"].split()[0]
    n["st_auc"] = float(sbest["auc"])
    n["st_ci"] = (float(sbest["ci_low"]), float(sbest["ci_high"]))
    n["st_ref"] = (float(sbest["auc_minus_ref"]), float(sbest["ref_low"]),
                   float(sbest["ref_high"]))
    n["st_net"] = (float(sbest["auc_minus_net"]), float(sbest["net_low"]),
                   float(sbest["net_high"]))
    sfail = next(r for r in stm if r["passes_rule_ref"] != "yes")
    n["st_fail_auc"] = float(sfail["auc"])
    n["st_fail_gap"] = (float(sfail["auc_minus_ref"]), float(sfail["ref_low"]),
                        float(sfail["ref_high"]))
    assert n["st_count"] == 2 and n["st_pass_ref"] == 1 and n["st_pass_net"] == 0
    assert n["st_tag"] == "S1", n["st_tag"]
    return n


# ---------------------------------------------------------------- helpers
def _new_textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return tf


def _add_run(paragraph, text, size, font, color, bold=False):
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.name = font
    run.font.color.rgb = color
    if bold:
        run.font.bold = True


def _add_runs(paragraph, text, size, font, color, bold_color=None):
    pos = 0
    for m in BOLD_RE.finditer(text):
        if m.start() > pos:
            _add_run(paragraph, text[pos:m.start()], size, font, color)
        _add_run(paragraph, m.group(1), size, font, bold_color or color, bold=True)
        pos = m.end()
    if pos < len(text):
        _add_run(paragraph, text[pos:], size, font, color)


def _set_bullet(paragraph, color=ACCENT, indent=0.34):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(indent)))
    pPr.set("indent", str(-Inches(indent)))
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(buClr, qn("a:srgbClr"))
    srgb.set("val", str(color))
    buSz = etree.SubElement(pPr, qn("a:buSzPct"))
    buSz.set("val", "90000")
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", BODY_FONT)
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", "\u2022")


def _add_accent_bar(slide, left, top, width=Inches(0.95), height=Inches(0.085)):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False


def _add_footer(slide, number):
    tf = _new_textbox(slide, Inches(0.7), Inches(7.02), Inches(9.8), Inches(0.28),
                      MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = FOOTER
    r.font.size = Pt(9)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT
    tf = _new_textbox(slide, Inches(11.9), Inches(7.02), Inches(0.73), Inches(0.28),
                      MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(number)
    r.font.size = Pt(9)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT


def _add_title(slide, text):
    size = 34 if len(text) <= 44 else 30
    tf = _new_textbox(slide, Inches(0.66), Inches(0.62), Inches(12.1), Inches(0.95),
                      MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = HEAD_FONT
    r.font.color.rgb = INK


def _add_body(slide, bullets, size=20):
    tf = _new_textbox(slide, Inches(0.7), Inches(1.72), Inches(11.95), Inches(5.1),
                      MSO_ANCHOR.MIDDLE)
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.06
        p.space_after = Pt(12)
        _add_runs(p, text, size, BODY_FONT, INK, bold_color=ACCENT_DARK)
        _set_bullet(p)


def _set_background(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_cover(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_background(slide, TINT)
    _add_accent_bar(slide, Inches(0.9), Inches(2.05), Inches(1.1), Inches(0.12))
    tf = _new_textbox(slide, Inches(0.9), Inches(2.35), Inches(11.5), Inches(1.9),
                      MSO_ANCHOR.TOP)
    p = tf.paragraphs[0]
    p.line_spacing = 1.03
    r = p.add_run()
    r.text = title
    r.font.size = Pt(48)
    r.font.bold = True
    r.font.name = HEAD_FONT
    r.font.color.rgb = INK
    tf = _new_textbox(slide, Inches(0.9), Inches(4.45), Inches(11.5), Inches(0.8))
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = subtitle
    r.font.size = Pt(20)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT


def _add_image_slide(slide, spec):
    _add_title(slide, spec["title"])
    img = ROOT / "out" / spec["image"]
    from PIL import Image
    w_px, h_px = Image.open(img).size
    box_l, box_t = Inches(0.7), Inches(1.62)
    box_w, box_h = Inches(11.93), Inches(4.62)
    ratio = min(int(box_w) / w_px, int(box_h) / h_px)
    w, h = int(w_px * ratio), int(h_px * ratio)
    left = box_l + (int(box_w) - w) // 2
    top = box_t + (int(box_h) - h) // 2
    slide.shapes.add_picture(str(img), left, top, w, h)
    tf = _new_textbox(slide, Inches(0.7), Inches(6.38), Inches(11.93), Inches(0.5),
                      MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _add_runs(p, spec["caption"], 15, BODY_FONT, SOFT, bold_color=ACCENT_DARK)


def _add_table_slide(slide, spec):
    _add_title(slide, spec["title"])
    rows_data = spec["rows"]
    n_rows, n_cols = len(rows_data) + 1, len(spec["header"])
    left, top = Inches(0.7), Inches(1.78)
    width, height = Inches(11.93), Inches(4.6)
    shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    table = shape.table
    widths = spec["widths"]
    for i, w in enumerate(widths):
        table.columns[i].width = Inches(w)
    table.rows[0].height = Inches(0.42)
    row_h = 0.58 if n_rows >= 8 else 0.62
    for j, text in enumerate(spec["header"]):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT_DARK
        cell.margin_left = cell.margin_right = Inches(0.07)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        _add_run(p, text, 12.5, BODY_FONT, PAPER, bold=True)
    for i, row in enumerate(rows_data, start=1):
        table.rows[i].height = Inches(row_h)
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = PAPER if i % 2 else ROW_TINT
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            _add_runs(p, text, 11.5, BODY_FONT, INK, bold_color=ACCENT_DARK)


def _add_notes(slide, text):
    if not text:
        return
    slide.notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------ slides
def build_slide_specs(n):
    simple_ci = f"{f3(n['simple'])} [{f3(n['simple_ci'][0])}, {f3(n['simple_ci'][1])}]"
    net_gap = n["net_gap_cat"]
    net_gap_txt = f"{f3(net_gap[0], True)} [{f3(net_gap[1], True)}, {f3(net_gap[2], True)}]"
    ct_gap_txt = (f"{f3(n['ct_best_ref'][0], True)} "
                  f"[{f3(n['ct_best_ref'][1], True)}, {f3(n['ct_best_ref'][2], True)}]")
    bl_gap_txt = (f"{f3(n['bl_ref'][0], True)} "
                  f"[{f3(n['bl_ref'][1], True)}, {f3(n['bl_ref'][2], True)}]")
    bl_net_txt = (f"{f3(n['bl_net'][0], True)} "
                  f"[{f3(n['bl_net'][1], True)}, {f3(n['bl_net'][2], True)}]")
    st_gap_txt = (f"{f3(n['st_ref'][0], True)} "
                  f"[{f3(n['st_ref'][1], True)}, {f3(n['st_ref'][2], True)}]")
    st_net_txt = (f"{f3(n['st_net'][0], True)} "
                  f"[{f3(n['st_net'][1], True)}, {f3(n['st_net'][2], True)}]")
    st_fail_gap_txt = (f"{f3(n['st_fail_gap'][0], True)} "
                       f"[{f3(n['st_fail_gap'][1], True)}, {f3(n['st_fail_gap'][2], True)}]")
    bl_short = n["bl_best_short"]
    bl_short = bl_short[0].upper() + bl_short[1:]
    bl_tag = n["bl_tag"]

    slides = []
    slides.append({"id": "cover", "layout": "title",
                   "title": "Can the OpAQ designs detect a stable bias?",
                   "subtitle": "Year 11 research project  \u00b7  progress report  \u00b7  "
                               "22 December 2026  \u00b7  muzamel Tokhi"})

    slides.append({
        "id": "question", "layout": "bullets", "title": "The big question",
        "body": [
            "People often stay close to a first number they see. We call it the **anchor**.",
            "Example: you see **10**, then you guess **12**. If you see **2**, you may guess **3**.",
            "The OpAQ team tested this with real people and shared the data. **I tested no people.**",
            "My question: **can the published OpAQ designs detect a stable bias at all?**",
            "Three checks today: reliability (Day 1), a pretend test (Test 1), and models (Test 2 and 3).",
        ],
        "notes": "OpAQ = The Open Anchoring Quest (Roseler et al., 2022). All results use their "
                 "published data (CC BY 4.0). There are zero new participants.",
    })
    slides.append({
        "id": "data", "layout": "bullets", "title": "What I used",
        "body": [
            "OpAQ data (R\u00f6seler et al., 2022). Free to use (CC BY 4.0). **No new participants.**",
            "95,735 answers in the full set. **69,034** clean answers stay. The models use **60,343** person-question rows.",
            "8,522 people, 35 studies, 351 questions.",
            "**57 features:** facts about the question, and how the person answered **other** questions. Never the answer itself.",
            "**4 scores:** score, restr_score, adjustment, absadjustment. **3 study types** with rows: online, lab, class.",
        ],
        "notes": "The model rows are people with 2 or more scored questions, after 181 outlier rows "
                 "were dropped. Field and mixed have no rows in the OpAQ data. The 4 scores: "
                 "score = (estimate - anchor) / (true - anchor); adjustment = estimate - anchor; "
                 "absadjustment = |estimate - anchor|; restr_score = score cut to 0..1.",
    })
    slides.append({
        "id": "metrics", "layout": "two-column", "title": "Two ways I score the answers",
        "columns": [
            "**r: reliability**\n\n"
            "- Can one answer predict the same person on another question?\n"
            "- Range \u22121 to 1.\n"
            "- **.30** is the line for \"reliable\".\n"
            "- Published average: **.126**.",
            "**AUC: who is in the top third?**\n\n"
            "- Label: the top third of people with the largest **pull** on each question.\n"
            "- Pull = how far the answer moved from the true value toward the anchor.\n"
            "- **.50** = coin toss. **1.00** = always right.\n"
            "- I hoped for **.55**. **.60+** would be a strong result.",
        ],
        "notes": "AUC is the chance that the model gives a random top-third row a higher score "
                 "than a random other row. Pull: 0 = stayed on the true value, 1 = landed on the "
                 "anchor. The top third is counted inside each question, over the kept people.",
    })
    slides.append({
        "id": "rule", "layout": "bullets", "title": "My honest rule, fixed before every run",
        "body": [
            "A new model passes only if its AUC is higher **and** the paired 95% range for the gap vs one earlier answer (.519) is fully above 0.",
            "A new model becomes the best only if the paired 95% range for the gap vs the current best model is fully above 0.",
            "Every model and setting is reported, pass or fail.",
            "No tuning on the test folds. The 5 folds are split **by question**, so no question or person is in two folds.",
        ],
        "notes": "The paired range comes from 1,000 bootstrap resamples over questions: the same "
                 "resample is used for both models. If the range includes 0, the two models are "
                 "'not clearly different'. Only people who answered 2 or more scored questions are kept.",
    })
    slides.append({
        "id": "day1", "layout": "image", "title": "Day 1 \u2014 is a person's bias reliable?",
        "image": "fig_reliability.png",
        "caption": "r = .064 across 35 studies. Published field average: .126. Only 2 of 35 studies reach .30.",
        "notes": "2,457 question pairs with 10 or more shared people. r by score: .064 (score), "
                 ".098 (restr_score), .133 (adjustment), .078 (absadjustment). By study type: "
                 ".067 online, .025 lab, .134 class. All 12 values stay below .30. Five studies "
                 "could not be checked because no person answered two questions.",
    })
    slides.append({
        "id": "day1b", "layout": "bullets", "title": "Day 1 \u2014 what the reliability check says",
        "body": [
            "I compared every pair of questions inside a study, across the people who answered **both** (2,457 pairs).",
            "Average **r = .064**. The published average is **.126**. Only **2 of 35** studies reach the .30 line.",
            "5 studies could not be checked: no person answered two questions.",
            "**Answer so far: no strong stable bias in people.** If I know one answer, I can guess another only a little.",
        ],
        "notes": "A study's r is the mean of its question-pair r values; the overall number is the "
                 "mean of the study r values, so each study counts once. r = .064 is lower than the "
                 "published .126, and far below the .30 line for 'reliable'.",
    })
    slides.append({
        "id": "test1", "layout": "image", "title": "Test 1 \u2014 the pretend test",
        "image": "fig_sim_recovery.png",
        "caption": "Recovery r: .77 with 1 question \u2192 .88 with 24. My prediction (near zero) was wrong.",
        "notes": "Pretend people got a known strong bias (pull SD .40, person bias SD .05, noise "
                 "SD .20) and answered 1, 3, 6, 12 or 24 questions. Recovery rises from .77 to .88 "
                 "and all 4 scores match. Zero-bias control: the spread (SD) of measured pull "
                 "falls from .119 at 1 question to .034 at 24. So the scores can find a strong "
                 "planted bias; a low real-data r means the real bias is weak or not stable.",
    })
    slides.append({
        "id": "test2fig", "layout": "image", "title": "Test 2 \u2014 the model race",
        "image": "fig_model_race.png",
        "caption": f"23 models on the same rows and folds. Simple model: {f3(n['simple'])}. "
                   f"CatBoost depth 4: {f3(n['cat'])}. Tuned net: {f3(n['net'])}.",
        "notes": "Round 1 tried 14 models (only the squared logistic model and the small neural "
                 "net passed vs the simple model). Round 2 tried 9 tree models (3 CatBoost "
                 "models passed vs the small net; depth 4 was best: .644). Round 3 (15 neural-net "
                 "settings) is in the footnote; its best is .647 but it does not beat CatBoost by "
                 "the rule. Rounds 4\u20137 are later today.",
    })
    rows = []
    rows.append(["Simple model", "1 logistic", "logistic, ridge 1.0", simple_ci,
                 f"Baseline. Gap vs one earlier answer {f3(n['simple_gap'][0], True)} "
                 f"[{f3(n['simple_gap'][1], True)}, {f3(n['simple_gap'][2], True)}]: not clear."])
    rows.append(["Round 1", "14 models", "small neural net (8 units, 120 steps)",
                 f"{f3(n['nn8'])} [{f3(n['nn8_ci'][0])}, {f3(n['nn8_ci'][1])}]",
                 "Passed vs the simple model."])
    rows.append(["Round 2", "9 tree models", "CatBoost, depth 4",
                 f"{f3(n['cat'])} [{f3(n['cat_ci'][0])}, {f3(n['cat_ci'][1])}]",
                 "Passed vs the simple model and vs the small net."])
    last4 = "No" if n["ct_pass_ref"] == 0 else "Yes"
    rows.append(["Round 3", "15 neural nets", "net, 128 units, 600 steps",
                 f"{f3(n['net'])} [{f3(n['net_ci'][0])}, {f3(n['net_ci'][1])}]",
                 f"No: vs CatBoost {net_gap_txt}."])
    rows.append(["Round 4", f"{n['ct_count']} CatBoost settings", "depth 5, 300 trees, lr .05",
                 f"{f3(n['ct_best_auc'])} [{f3(n['ct_best_ci'][0])}, {f3(n['ct_best_ci'][1])}]",
                 f"No: vs depth 4 {ct_gap_txt}."])
    r5_rule = (f"No: vs depth 4 {bl_gap_txt}." if n["bl_pass_ref"] == 0
               else f"Yes: vs depth 4 {bl_gap_txt}.")
    rows.append(["Rounds 5\u20136", f"{n['bl_count']} blends",
                 "log-odds blend, CatBoost + net",
                 f"{f3(n['bl_auc'])} [{f3(n['bl_ci'][0])}, {f3(n['bl_ci'][1])}]", r5_rule])
    st_rule = (f"Yes: vs depth 4 {st_gap_txt}." if n["st_pass_ref"] == 1
               else f"No: vs depth 4 {st_gap_txt}.")
    rows.append(["Round 7", f"{n['st_count']} stacks", "stack, CatBoost + net",
                 f"{f3(n['st_auc'])} [{f3(n['st_ci'][0])}, {f3(n['st_ci'][1])}]",
                 st_rule])
    slides.append({
        "id": "rounds", "layout": "table", "title": "Test 2 \u2014 every round at a glance",
        "header": ["Round", "Tried", "Best model", "AUC [95% range]", "Did it beat the best model by the rule?"],
        "widths": [1.15, 1.45, 3.0, 2.05, 4.28], "rows": rows,
        "notes": "All rounds use the same 60,343 rows, 57 features, 5 folds by question and "
                 "score column. Round 1: small net 8 units, 120 steps .619. Round 2: CatBoost "
                 "depth 4 .644 (best single model by the rule). Round 3: tuned net 128 units, 600 "
                 "steps .647, gap vs CatBoost +.003 [-.012, +.020]. Round 4: 32 CatBoost settings, "
                 "best depth 5 300 trees .644, gap vs depth 4 -0.000 [-.010, +.008]. Round 5: "
                 "4 blends. Round 6: 6 more blends, best C3 .654, gap vs depth 4 +.010 "
                 "[-.000, +.022], 0 of 10 pass. Round 7: 2 stacks, weights learned on the training "
                 "folds only; S1 (CatBoost depth 4 + tuned net) .650, gap vs depth 4 +.006 "
                 "[+.000, +.015], passes by a very small margin; S2 .648, does not pass. "
                 "Details: out/model_race*.csv and summaries.",
    })
    slides.append({
        "id": "round4", "layout": "bullets", "title": "Round 4 \u2014 can tuning push CatBoost higher?",
        "size": 19,
        "body": [
            f"{n['ct_count']} CatBoost settings, fixed before the runs: depth 3\u20138, more trees, slower learning, L2, subsampling, columns, tree shape.",
            f"AUC runs from **{f3(n['ct_min'])} to {f3(n['ct_best_auc'])}**. All {n['ct_count']} pass vs the simple model.",
            f"Best: depth 5, 300 trees, lr .05: **{f3(n['ct_best_auc'])}** [{f3(n['ct_best_ci'][0])}, {f3(n['ct_best_ci'][1])}]. Gap vs depth 4: **{ct_gap_txt}**. Not clearly higher.",
            f"**{n['ct_pass_ref']} of {n['ct_count']}** beat CatBoost, depth 4 by the rule. The ceiling is flat near {f3(n['ct_ref'])}.",
            "Extra features (anchor value, gap size, question size, share of top thirds) gave no gain: .634\u2013.644 vs .644.",
            "Caveat: the 32 settings were compared on the same 5 folds, so the best of 32 can look a bit better by chance.",
        ],
        "notes": "The option check before the run caught an invalid CatBoost option (max_leaves "
                 "with Depthwise growth); it was changed to Lossguide and the check now runs "
                 "before every grid. Files: out/model_race_cat_tune.csv, "
                 "out/model_race_cat_tune_summary.txt, out/model_race_extra_feat_summary.txt.",
    })
    net_names = " and ".join(n["bl_pass_net_names"]) or "none"
    r5_bullets = [
        f"{n['bl_count']} blends, fixed before the runs: 5-seed CatBoost; CatBoost + tuned net (equal, weighted 0.6/0.4 and 0.4/0.6, rank average, log-odds average); 3-model averages with the simple logistic model or hist GBDT.",
        f"Seeds alone: 5-seed CatBoost, depth 5 = {f3(n['seed_auc'])}. No gain.",
        f"Best point AUC ({bl_tag}, {bl_short}): **{f3(n['bl_auc'])}** [{f3(n['bl_ci'][0])}, {f3(n['bl_ci'][1])}]. Gap vs depth 4: **{bl_gap_txt}**. Gap vs tuned net: **{bl_net_txt}**.",
        f"Passes vs CatBoost, depth 4 by the rule: **{n['bl_pass_ref']} of {n['bl_count']}**. Passes vs the tuned net: **{n['bl_pass_net']} of {n['bl_count']}** ({net_names}: 0.6 weight on the net), but not vs depth 4.",
        f"The point AUC rises to **{f3(n['bl_auc'])}**, but the paired 95% range still includes 0. **CatBoost, depth 4 stays the best model by the rule.**",
    ]
    slides.append({
        "id": "round5", "layout": "bullets",
        "title": "Rounds 5\u20136 \u2014 seeds and blends: can they go higher?",
        "size": 18, "body": r5_bullets,
        "notes": "All 10 candidates (AUC): " + "; ".join(
            f"{tag} {f3(a)}" for tag, a in n["bl_all"]) + ". Nothing is fitted on the test "
            "folds. B1 = 5-seed CatBoost depth 5 (300 trees); B2 = probability average CatBoost "
            "depth 5 + tuned net; B3 = rank average of the two; B4 = probability average of "
            "5-seed CatBoost and the tuned net; C1/C2 = probability average 0.6/0.4 and 0.4/0.6 "
            "of 5-seed CatBoost and the tuned net; C3/C4 = log-odds average 0.5/0.5 and 0.4/0.6; "
            "C5/C6 = equal average of 5-seed CatBoost, tuned net and the simple logistic model "
            "or hist GBDT 31 leaves. Best blend C3: gap vs CatBoost depth 4 +.0099 "
            "[-.0004, +.0224]; vs tuned net +.0072 [-.0003, +.0141]. Tables: "
            "out/model_race_blend.csv, out/model_race_blend2.csv and their summaries.",
    })
    s7_bullets = [
        f"**{n['st_count']} stacks**, fixed before the run. Weights are learned on the training folds only: inner splits by question give honest guesses, then the weight fit uses those guesses alone.",
        f"S1 = CatBoost, depth 4 + tuned net: **{f3(n['st_auc'])}** [{f3(n['st_ci'][0])}, {f3(n['st_ci'][1])}]. Gap vs depth 4: **{st_gap_txt}**: passes the rule, but only just (lower end +.0001).",
        f"S1 vs the tuned net: **{st_net_txt}** \u2014 not clearly better. S2 (adds hist GBDT): {f3(n['st_fail_auc'])}, gap vs depth 4 {st_fail_gap_txt}: does not pass.",
        "Weights mostly favour CatBoost: mean +0.68 CatBoost, +0.16 tuned net (raw log-odds).",
        f"**{n['st_tag']} is the first model to pass the rule vs the best single model \u2014 by a very small margin.** It still needs the 16-group check. Best point AUC is still C3 (.654).",
    ]
    slides.append({
        "id": "round7", "layout": "bullets",
        "title": "Round 7 \u2014 a small stacked blend",
        "size": 19, "body": s7_bullets,
        "notes": "Nested split by question: for each outer fold k, the base models guess the "
                 "4 training folds through inner splits (fit on 3 folds, guess the 4th). The meta "
                 "model (logistic on log-odds, ridge 1.0, intercept) is fitted on those inner "
                 "guesses only; features are rebuilt inside every split. Base models: CatBoost "
                 "depth 4 (300 trees), tuned net (128 units, 600 steps), hist GBDT 31 leaves. "
                 "S1 .650129 [.609940, .687041], vs depth 4 +.006365 [+.000123, +.015429], vs net "
                 "+.003622 [-.007478, +.014221]; S2 .648239, vs depth 4 +.004475 [-.003458, "
                 "+.014424]. Mean raw log-odds weights: S1 cat +0.676, net +0.159; S2 cat +0.455, "
                 "net +0.134, hist +0.223. Files: out/model_race_stack.csv, "
                 "out/model_race_stack_summary.txt. Caveat: the base models were chosen in earlier "
                 "rounds on the same 5 folds.",
    })
    slides.append({
        "id": "why", "layout": "bullets", "title": "Why do the models go higher?",
        "size": 19,
        "body": [
            "Question facts only: **.623** (CatBoost), **.621** (tuned net). Other answers only: **.525** and **.533**.",
            "Without the anchor position: .636 (CatBoost), .609 (tuned net).",
            "Task-type dummies + anchor position: .601. Add the gap to the true value: .625.",
            "240 questions with a low and a high anchor: low anchor **37.5%** in the top third, high anchor **28.8%**.",
            "Preference questions: 20 of 20 favour the low anchor (.663 vs .011). Lightness: 0 of 3 (.016 vs .737).",
            "The gain comes from **facts about the question**, not a stable bias in the person.",
        ],
        "notes": "Extra checks on the same rows and folds (out/model_race_gbdt_why.txt, "
                 "out/model_race_nn_tune_why.txt, out/model_race_drivers.txt). The model learns "
                 "which anchor a person saw, the gap to the true value, and the task type. This "
                 "is a property of the question, not a stable trait of the person.",
    })
    slides.append({
        "id": "test3fig", "layout": "image", "title": "Test 3 \u2014 does it hold in 16 groups?",
        "image": "fig_gbdt_by_subset.png",
        "caption": "CatBoost (green) vs the simple model (grey). CatBoost passes the rule in 12 of 16 groups; class fails (small, tentative).",
        "notes": "4 scores x 3 study types with rows = 12 groups, plus all data x 4 scores = 16 "
                 "groups. CatBoost, depth 4 passes the rule vs the simple model in 12 of 16 groups "
                 "(all outside class). In class it fails: CatBoost .624 to .634 vs the simple "
                 "model .646 to .671, and the gap to one earlier answer includes 0. Class has 596 "
                 "rows, 6 questions and 2 studies.",
    })
    slides.append({
        "id": "test3net", "layout": "bullets", "title": "Test 3 \u2014 the tuned net against CatBoost",
        "body": [
            "The tuned net (128 units, 600 steps) passes vs the simple model in **12 of 16** groups (all except class).",
            "It beats CatBoost by the rule in **0 of 16** groups.",
            "CatBoost is clearly better in 3 lab cells: score .626 vs .591, adjustment .626 vs .591, absadjustment .653 vs .625.",
            "The other 13 groups are not clearly different. Example all \u00d7 score: .647 vs .644, gap +.003 [\u2212.012, +.020].",
            "Class is small (596 rows, 6 questions): treat it as tentative.",
        ],
        "notes": "All 16 groups are in out/model_race_nn_tune_by_subset.csv and in the final "
                 "report. The paired 95% range for the gap vs CatBoost includes 0 in 13 of 16 "
                 "groups; the 3 lab cells have a range fully below 0.",
    })
    slides.append({
        "id": "codereview", "layout": "bullets", "title": "Code review \u2014 what I checked",
        "size": 18,
        "body": [
            "**No leakage:** folds split by question; other-answer clues rebuilt inside each fold; labels built per question.",
            "**Checks:** every script reproduces earlier numbers (.537, .644, .647). Pooled AUC .5368 vs fold-normalised .5370: the metric is stable.",
            "**Extra features:** 4 groups tried (anchor, gap, question size, share of top thirds). All neutral or worse (.634\u2013.644 vs base .644). The 57 features stay.",
            "**Fixed:** one tree option (max_leaves with Depthwise) was invalid. I switched to Lossguide and added an option check before every run.",
            "**Limits:** 32 settings, 10 blends and 2 stacks were compared on the same 5 folds, so the best can look a bit better by chance. LightGBM and XGBoost were not run (missing libomp)."
        ],
        "notes": "Code review of scripts/partb_model.py, model_race.py, model_race_gbdt.py, "
                 "model_race_nn_tune.py, model_race_nn_tune_by_subset.py, model_race_gbdt_by_subset.py, "
                 "model_race_cat_tune.py, model_race_blend.py, model_race_blend2.py, "
                 "model_race_stack.py and the "
                 "reliability/simulation scripts. Extra-feature test: "
                 "scripts/model_race_extra_feat.py -> out/model_race_extra_feat_summary.txt. "
                 "No data leakage was found.",
    })
    slides.append({
        "id": "answer", "layout": "bullets", "title": "The answer (22 December 2026)",
        "body": [
            "In the simulation, yes: with a strong bias and small noise, the scores find it (r = .77 with 1 question, .88 with 24).",
            "In the real OpAQ data there is no clear stable bias in people: reliability r is .064 to .133 (all below .30), the simple model (AUC .537) is not clearly better than one earlier answer, and the best models (CatBoost .644, tuned neural net .647, and blends at .650 to .654) gain mostly from facts about the question \u2014 which anchor a person saw, and the task type.",
            "So the designs can predict who is in the top third on a new question \u2014 a stacked blend at .650 is the first to pass my rule against the best single model, but only by a very small margin \u2014 and they do not show a strong stable bias in people.",
        ],
        "notes": "This is the 3-sentence answer from out/final_report.md.",
    })
    slides.append({
        "id": "next", "layout": "bullets", "title": "What comes next",
        "body": [
            "Test the anchor-position effect directly: low vs high anchor inside the same question.",
            "Get more class and lab data to check the small groups.",
            "Try LightGBM and XGBoost when the missing library can be installed.",
            "Check the stacked blend S1 (.650) on the 4 scores and 3 study types, and compare it with C3 (.654).",
            "Keep the rule: a new model must pass the paired rule, not just a higher point AUC.",
            "Thank you. Questions?",
        ],
        "notes": "Limits: class is small (596 rows, 6 questions, 2 studies); the simulation uses "
                 "a strong bias and small noise; many models and settings were tried, so the best "
                 "point AUC can be a little optimistic. The fixed rules and the 16-group checks "
                 "reduce this risk but do not remove it.",
    })
    return slides


# ------------------------------------------------------------------ build
def build(prs, slides):
    _add_cover(prs, slides[0]["title"], slides[0]["subtitle"])
    for i, spec in enumerate(slides[1:], start=2):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        _set_background(slide, PAPER)
        _add_accent_bar(slide, Inches(0.7), Inches(0.47))
        layout = spec["layout"]
        if layout == "image":
            _add_image_slide(slide, spec)
        elif layout == "table":
            _add_table_slide(slide, spec)
        elif layout == "two-column":
            _add_title(slide, spec["title"])
            for k, text in enumerate(spec["columns"]):
                left = Inches(0.7) if k == 0 else Inches(6.85)
                tf = _new_textbox(slide, left, Inches(1.75), Inches(5.75), Inches(5.0),
                                  MSO_ANCHOR.TOP)
                lines = text.split("\n")
                first = True
                for line in lines:
                    if not line.strip():
                        continue
                    p = tf.paragraphs[0] if first else tf.add_paragraph()
                    first = False
                    p.line_spacing = 1.06
                    if line.startswith("- "):
                        p.space_after = Pt(11)
                        _add_runs(p, line[2:], 19, BODY_FONT, INK, bold_color=ACCENT_DARK)
                        _set_bullet(p)
                    else:
                        p.space_after = Pt(12)
                        _add_runs(p, line.replace("**", ""), 24, HEAD_FONT, ACCENT_DARK)
        else:
            _add_title(slide, spec["title"])
            _add_body(slide, spec["body"], size=spec.get("size", 20))
        _add_footer(slide, i)
        _add_notes(slide, spec.get("notes"))


def main():
    n = numbers()
    slides = build_slide_specs(n)
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    build(prs, slides)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved {OUT}")
    print(f"Slides: {len(prs.slides)}")
    for i, slide in enumerate(prs.slides, start=1):
        title = ""
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                title = shape.text_frame.text.strip().split("\n")[0]
                break
        print(f"  {i:2d}. {title}")


if __name__ == "__main__":
    main()
