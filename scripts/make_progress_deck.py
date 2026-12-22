#!/usr/bin/env python3
"""Build the Year 7 progress deck as a real PowerPoint file.

Output: out/progress_deck_year7.pptx (11 slides, 16:9, speaker notes).
Needs: python-pptx.

The text and numbers match the cloud slides artifact
"Project progress in simple words (Years 7+)" and the Week 2 outputs
(out/sim_recovery.csv, out/partb_results.csv, out/partb_summary.txt).
"""

import csv
from pathlib import Path
import re

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (
    XL_CHART_TYPE,
    XL_LABEL_POSITION,
    XL_TICK_LABEL_POSITION,
    XL_TICK_MARK,
)
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "progress_deck_year7.pptx"

# Colours and fonts (same theme as the cloud deck).
INK = RGBColor(0x1A, 0x1A, 0x1D)
SOFT = RGBColor(0x5C, 0x5C, 0x66)
ACCENT = RGBColor(0x5E, 0x77, 0x4E)
ACCENT_DARK = RGBColor(0x3F, 0x52, 0x34)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xE5, 0xE9, 0xE3)
GRID = RGBColor(0xD9, 0xDD, 0xD5)

HEAD_FONT = "Arial Rounded MT Bold"
BODY_FONT = "Arial"
FOOTER = "Project progress in simple words"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

# Slide 7 chart numbers (out/partb_results.csv, subset = all).
CHART_TITLE = "AUC by study type (0.50 = coin toss)"
CHART_GROUPS = ["All data", "Online", "Lab", "Class"]
CHART_VALUES = [0.537, 0.535, 0.577, 0.671]
CHART_CAPTION = "0.500 = coin toss. The class group has only 2 studies and 6 questions."

TITLE = "Can people spot a trick with numbers?"
SUBTITLE = "Our research project, in simple words. All numbers are real."

SLIDES = [
    {
        "title": "The big question",
        "body": [
            "People often pick a number close to a first number they see. This is called an **anchor**.",
            "Example: you first see **10**. Then you pick **12**. If you first see **2**, you may pick **3**.",
            "Our question: **can a simple computer program see this pattern?**",
        ],
    },
    {
        "title": "What we used",
        "body": [
            "Another team did the tests and shared their data. **We did not test any people.**",
            "The team is **OpAQ**. They let anyone use their data.",
            "There are **95,735** answers in the full set.",
            "We kept **69,034** answers after we removed answers that looked strange.",
        ],
        "notes": "Source: OpAQ (The Open Anchoring Quest), Röseler et al., 2022. "
        "The data is free to use (CC BY 4.0). We did not run any new tests with people.",
    },
    {
        "title": "Test 1: Can a computer find the pattern?",
        "body": [
            "We made pretend people and gave them a known bias. We **knew** how big the effect was.",
            "We checked: does our score track the bias we set? **0** means no link, **1** means a perfect link.",
            "With only **1** question per person, the score got **0.77** (77%).",
            "With **24** questions per person, it got **0.88** (88%).",
            "It worked with all **4** ways we scored the answers.",
        ],
        "notes": "This is a pretend test. Each pretend person answered n questions from one study, "
        "and we compared the score with the bias we set (correlation r). "
        "The effect we put in was strong, and the noise was small. So the computer can find it. "
        "Real people may be different.",
    },
    {
        "title": "Test 2: Can we guess who moved a lot?",
        "body": [
            "For each question, we marked the **top third** of people who changed the number the most. "
            "We call this **high pull**.",
            "**Pull** means how far a person moved a number away from where it started.",
            "The clues our computer uses are: facts about the question, and how the person answered **other** questions.",
            "We used **60,343** answers from **8,522** people and **351** questions.",
            "We let the computer learn on 4 parts of the questions, then checked it on the 5th part. "
            "This means no answers leaked.",
        ],
        "notes": "These 60,343 rows are people who answered at least 2 scored questions. "
        "We used the same rows for all 4 scores and the study-type subsets.",
    },
    {
        "title": "What is AUC?",
        "body": [
            "**AUC** is a score from 0 to 1. It tells us how well the computer picks the right group.",
            "**0.50** means the computer is just guessing, like tossing a coin.",
            "**1.00** means it is always right.",
            "We hoped for about **0.55**. That is a small sign of real skill.",
            "A score of **0.60 or more** would be a strong result.",
            "**0.537** means the computer is right a little more often than a coin toss.",
        ],
        "notes": 'AUC is a standard way to score a "yes/no" guess: it is the chance that the computer '
        'scores a random person in the top third higher than a random person who is not. '
        'It is short for "area under the curve".',
    },
    {
        "title": "What we found",
        "layout": "chart",
        "sentence": "Our model scored 0.537. That is only a little above a coin toss (0.50).",
        "notes": "Numbers: all 0.537 (95% interval 0.512 to 0.556); online 0.535 (0.510 to 0.561); "
        "lab 0.577 (0.527 to 0.624); class 0.671 (0.625 to 0.729). "
        "The class group has only 2 studies and 6 questions, so it is uncertain.",
    },
    {
        "title": "Was our model better than a simple guess?",
        "body": [
            'A simple guess: "pick the biggest group every time". It gets 66.7% right, '
            "but its AUC is only **0.500**.",
            'A one-question guess: "just use one other question the person answered". '
            "Its AUC is **0.519**.",
            "Our model's AUC is **0.537**. That is **0.018** higher than the one-question guess.",
            "But the true gap could be from **-0.006** to **+0.038**. That range includes zero.",
            "So we **cannot say** our model is clearly better than one single question.",
        ],
        "notes": "The gap is AUC(model) minus AUC(one item), with a 95% bootstrap interval over questions. "
        "The interval includes zero, so the improvement is not clear. "
        "The majority guess gets 66.7% right because the top third is compared with the rest, "
        "but it cannot rank people, so its AUC is 0.500.",
    },
    {
        "title": "Does the result change by study type?",
        "body": [
            "**Online** (45,526 answers): AUC 0.535. Close to guessing.",
            "**Lab** (14,221 answers): AUC 0.577. A little better.",
            "**Class** (596 answers): AUC 0.671. Better, but only **2** studies and **6** questions.",
            "We tried **4** ways to score the answers. Three gave the same AUC. "
            "The fourth, **absadjustment**, gave **0.571**.",
        ],
        "notes": "The class result is tentative because it comes from a very small set of questions. "
        "The other two study types the OpAQ code lists (field and mixed) have no rows in the data. "
        "By score, all studies: score 0.537, restr_score 0.537, adjustment 0.537, "
        "absadjustment 0.571 [0.534, 0.608]. The lab group with absadjustment reaches "
        "0.612 [0.548, 0.676], the only cell outside class at or above 0.60.",
    },
    {
        "title": "What does this mean?",
        "body": [
            "Our simple model can only **slightly** tell who changed the number a lot.",
            "It is **not clearly better** than one single question.",
            "The **lab** group does a little better. The **class** group needs more data before we trust it.",
            "No **clear strong result** (AUC 0.60 or more) shows up, except in the very small class group. "
            "One lab test reached 0.61 with one scoring way, but its range is wide.",
            "Our honest answer: **the pattern was clear in the pretend test, but hard to spot in real answers**.",
        ],
        "notes": "The pretend test (Part A) put in a strong effect (pull SD 0.40, person bias SD 0.05, noise SD 0.20), "
        "so the computer can find it. This does not mean real people are consistent or inconsistent. "
        "By study type, class is the only group at or above .60 in the score column (2 studies, 6 questions; "
        "one other answer alone gives .621 there). Outside class, the only cell at or above .60 is "
        "lab with absadjustment: 0.612 [0.548, 0.676].",
    },
    {
        "title": "What comes next",
        "body": [
            "We want to check the result with **more ways** to score the answers.",
            "We will look at the **lab** group, because it did a little better.",
            "We will try to get **more class data** to test the class result.",
            "We will keep the project **honest**: a small result is still a result.",
            "Thank you for listening!",
        ],
    },
]

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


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
    """Add text runs; **x** becomes bold text in bold_color."""
    pos = 0
    for m in BOLD_RE.finditer(text):
        if m.start() > pos:
            _add_run(paragraph, text[pos:m.start()], size, font, color)
        _add_run(paragraph, m.group(1), size, font, bold_color or color, bold=True)
        pos = m.end()
    if pos < len(text):
        _add_run(paragraph, text[pos:], size, font, color)


def _set_bullet(paragraph, color=ACCENT, indent=0.36):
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
    tf = _new_textbox(
        slide, Inches(0.7), Inches(7.0), Inches(6.0), Inches(0.28), MSO_ANCHOR.MIDDLE
    )
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = FOOTER
    r.font.size = Pt(10)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT
    tf = _new_textbox(
        slide, Inches(11.9), Inches(7.0), Inches(0.73), Inches(0.28), MSO_ANCHOR.MIDDLE
    )
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(number)
    r.font.size = Pt(10)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT


def _add_title(slide, text):
    size = 36 if len(text) <= 36 else 32
    tf = _new_textbox(slide, Inches(0.66), Inches(0.72), Inches(12.0), Inches(1.0), MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = HEAD_FONT
    r.font.color.rgb = INK


def _add_body(slide, bullets):
    tf = _new_textbox(
        slide, Inches(0.7), Inches(1.75), Inches(11.95), Inches(5.0), MSO_ANCHOR.MIDDLE
    )
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.08
        p.space_after = Pt(14)
        _add_runs(p, text, 22, BODY_FONT, INK, bold_color=ACCENT_DARK)
        _set_bullet(p)


def _set_background(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    _set_background(slide, TINT)
    _add_accent_bar(slide, Inches(0.9), Inches(2.2), Inches(1.1), Inches(0.12))
    tf = _new_textbox(slide, Inches(0.9), Inches(2.5), Inches(11.5), Inches(1.85), MSO_ANCHOR.TOP)
    p = tf.paragraphs[0]
    p.line_spacing = 1.04
    r = p.add_run()
    r.text = TITLE
    r.font.size = Pt(54)
    r.font.bold = True
    r.font.name = HEAD_FONT
    r.font.color.rgb = INK
    tf = _new_textbox(slide, Inches(0.9), Inches(4.55), Inches(11.5), Inches(0.7))
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = SUBTITLE
    r.font.size = Pt(24)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT


def _add_chart_slide(slide, spec):
    _add_title(slide, spec["title"])
    tf = _new_textbox(slide, Inches(0.7), Inches(1.82), Inches(11.95), Inches(0.55))
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = spec["sentence"]
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT

    data = CategoryChartData()
    data.categories = CHART_GROUPS
    data.add_series("Our model", CHART_VALUES)
    frame = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.7),
        Inches(2.38),
        Inches(11.93),
        Inches(4.08),
        data,
    )
    chart = frame.chart
    chart.font.name = BODY_FONT
    chart.font.size = Pt(14)
    chart.font.color.rgb = INK
    _chart_area_no_fill(chart)
    chart.has_legend = False

    chart.has_title = True
    title_tf = chart.chart_title.text_frame
    title_tf.text = CHART_TITLE
    tp = title_tf.paragraphs[0]
    for r in tp.runs:
        r.font.size = Pt(18)
        r.font.bold = True
        r.font.name = HEAD_FONT
        r.font.color.rgb = INK

    plot = chart.plots[0]
    plot.gap_width = 70
    plot.vary_by_categories = False
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format = "0.000"
    labels.number_format_is_linked = False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size = Pt(16)
    labels.font.bold = True
    labels.font.name = BODY_FONT
    labels.font.color.rgb = INK

    series = plot.series[0]
    fills = [ACCENT_DARK, ACCENT, ACCENT, ACCENT]
    for i, color in enumerate(fills):
        point = series.points[i]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color
        point.format.line.fill.background()

    value_axis = chart.value_axis
    value_axis.minimum_scale = 0.4
    value_axis.maximum_scale = 0.8
    value_axis.major_unit = 0.1
    value_axis.has_major_gridlines = True
    value_axis.major_gridlines.format.line.color.rgb = GRID
    value_axis.major_gridlines.format.line.width = Pt(0.75)
    value_axis.tick_labels.number_format = "0.00"
    value_axis.tick_labels.number_format_is_linked = False
    value_axis.tick_labels.font.size = Pt(13)
    value_axis.tick_labels.font.name = BODY_FONT
    value_axis.tick_labels.font.color.rgb = SOFT
    value_axis.format.line.fill.background()
    value_axis.major_tick_mark = XL_TICK_MARK.NONE
    value_axis.has_title = False

    cat_axis = chart.category_axis
    cat_axis.tick_labels.font.size = Pt(16)
    cat_axis.tick_labels.font.name = BODY_FONT
    cat_axis.tick_labels.font.color.rgb = INK
    cat_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    cat_axis.format.line.color.rgb = SOFT
    cat_axis.format.line.width = Pt(1.0)
    cat_axis.major_tick_mark = XL_TICK_MARK.NONE
    cat_axis.has_major_gridlines = False

    tf = _new_textbox(slide, Inches(0.7), Inches(6.52), Inches(11.95), Inches(0.32))
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = CHART_CAPTION
    r.font.size = Pt(13)
    r.font.name = BODY_FONT
    r.font.color.rgb = SOFT


def _chart_area_no_fill(chart):
    """Give the chart area no fill and no border."""
    cs = chart._chartSpace
    spPr = cs.find(qn("c:spPr"))
    if spPr is not None:
        cs.remove(spPr)
    spPr = etree.Element(qn("c:spPr"))
    chart_el = cs.find(qn("c:chart"))
    chart_el.addnext(spPr)
    etree.SubElement(spPr, qn("a:noFill"))
    ln = etree.SubElement(spPr, qn("a:ln"))
    etree.SubElement(ln, qn("a:noFill"))


def _add_notes(slide, text):
    if not text:
        return
    notes = slide.notes_slide
    notes.notes_text_frame.text = text


def _check_chart_values():
    """The chart numbers must match the Week 2 Part B output."""
    path = ROOT / "out" / "partb_results.csv"
    auc = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["score"] == "score":
                auc[row["subset"]] = round(float(row["auc"]), 3)
    got = [auc[s] for s in ("all", "online", "lab", "class")]
    if got != CHART_VALUES:
        raise SystemExit(f"Chart values {CHART_VALUES} do not match {path}: {got}")


def build():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    _add_cover(prs)

    for i, spec in enumerate(SLIDES, start=2):
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        _set_background(slide, PAPER)
        _add_accent_bar(slide, Inches(0.7), Inches(0.55))
        if spec.get("layout") == "chart":
            _add_chart_slide(slide, spec)
        else:
            _add_title(slide, spec["title"])
            _add_body(slide, spec["body"])
        _add_footer(slide, i)
        _add_notes(slide, spec.get("notes"))

    prs.save(OUT)
    return prs


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    _check_chart_values()
    prs = build()
    print(f"Saved {OUT}")
    print(f"Slides: {len(prs.slides)}")
    for i, slide in enumerate(prs.slides, start=1):
        title = ""
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                title = shape.text_frame.text.strip().split("\n")[0]
                break
        has_notes = slide.has_notes_slide and bool(slide.notes_slide.notes_text_frame.text.strip())
        print(f"  {i:2d}. {title}  (notes: {'yes' if has_notes else 'no'})")


if __name__ == "__main__":
    main()
