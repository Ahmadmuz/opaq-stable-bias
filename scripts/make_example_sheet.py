"""Build a small example sheet from the OpAQ item-level dataset (opaq_70a.csv).

Input:  data/opaq_70a.csv   (downloaded from https://osf.io/download/s4zgw/)
Output: out/opaq_example_sheet.xlsx
        out/opaq_example_rows.csv
"""
import csv
import math
from collections import Counter
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

SRC = "data/opaq_70a.csv"
OUT_XLSX = "out/opaq_example_sheet.xlsx"
OUT_CSV = "out/opaq_example_rows.csv"

KEY = ["id", "reference_short", "participant_id", "anchoring_item", "true_value",
       "anchor", "anchorhigh", "estimate", "adjustment", "score", "restr_score"]

with open(SRC, newline="", encoding="utf-8", errors="replace") as f:
    rows = list(csv.DictReader(f))

header = list(rows[0].keys())
assert len(header) == 40, len(header)


def pick(ref, item, n_each=3):
    """Take n_each high-anchor and n_each low-anchor rows with complete scores."""
    rr = [x for x in rows
          if x["reference_short"] == ref and x["anchoring_item"] == item
          and x["estimate"] not in ("NA", "") and x["score"] not in ("NA", "")]
    hi = [x for x in rr if x["anchorhigh"] == "1"][:n_each]
    lo = [x for x in rr if x["anchorhigh"] == "0"][:n_each]
    out = []
    for a, b in zip(hi, lo):
        out += [a, b]
    return out


example = (pick("Bahník & Strack, 2016, Study 1", "Price of an average new car (USD)")
           + pick("Cheek & Norem, 2020", "Meat eaten per year by American (pounds)")
           + pick("Cheek & Norem, 2017", "Year the telephone was invented", n_each=2))
assert len(example) == 16, len(example)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(KEY)
    for x in example:
        w.writerow([x[k] for k in KEY])

# ---- plain-language column guide (all 40 columns, in file order) ----
GUIDE = [
    ("", "Row number of this row in the OpAQ file (1 to 99,279, with gaps). Unique for every row. In out/opaq_clean.csv it is called row_id.", "core"),
    ("id", "Number printed on the row, but NOT unique: some studies reuse it (3 studies in the raw file, 2 in out/opaq_clean.csv). Use row_id in out/opaq_clean.csv as the key.", "info"),
    ("reference_short", "Short study name, e.g. 'Cheek & Norem, 2020'. Groups rows into studies.", "core"),
    ("reference", "Full APA reference of the study.", "info"),
    ("link", "Link to the original data of that study.", "info"),
    ("participant_id", "Person number inside that study. Together with reference_short it names one person.", "core"),
    ("sex", "1 = male, 2 = female, 3 = diverse, NA = not reported. Filled for 74% of clean rows.", "info"),
    ("age", "Age in years, NA = not reported. Filled for 74% of clean rows.", "info"),
    ("anchoring_item", "The question that was asked, e.g. 'Year the telephone was invented'.", "core"),
    ("true_value", "The correct answer for that question. Sometimes an unanchored mean instead.", "core"),
    ("anchor", "The number shown to the person before they answered.", "core"),
    ("anchorhigh", "1 = high anchor, 0 = low anchor (the larger or smaller anchor of the design, not 'above the true value'). Check it: in 60 study-items (8,134 clean rows) every anchor value has the same code.", "core"),
    ("estimate", "The answer the person gave.", "core"),
    ("tasktype", "Kind of question, e.g. price, quantity, age, distance.", "info"),
    ("direction", "1 = person knew which way to adjust, 0 = did not know (e.g. comparative question).", "info"),
    ("incentive", "0 = none, 1 = paid for taking part, 2 = paid for accuracy.", "info"),
    ("comparative_question", "1 = the study first asked 'more or less than the anchor?', else 0.", "info"),
    ("experiment_type", "1 = online, 2 = lab, 3 = class, 4 = field, 5 = mixed.", "info"),
    ("stimulitype", "1 = plain text, 2 = rich text, 3 = image/audio/video, 4 = text+media, 9 = other.", "info"),
    ("sampletype", "1 = lay people, 2 = experts, 3 = mixed.", "info"),
    ("scaletype", "1 = open answer, 2 = answer with limits, 3 = visual scale.", "info"),
    ("anchortype", "1 = random, 2 = fixed without reason, 3 = relevant to the question, 4 = self-made.", "info"),
    ("published", "The authors' R script reads it as 0 = unpublished, 1 = pre-print, 2 = peer-reviewed. labels.txt lists only 0 and 1.", "info"),
    ("adjustment", "estimate minus anchor. Negative = estimate is below the anchor.", "core"),
    ("absadjustment", "Absolute size of adjustment (always positive).", "info"),
    ("score", "How far the estimate moved from the anchor to the true value: (estimate - anchor) / (true_value - anchor). 1 = landed on the truth, 0 = stayed on the anchor.", "core"),
    ("restr_score", "Same as score, but cut off at 0 and 1 (stops values outside that range).", "core"),
    ("ref", "Internal study number used by the OpAQ authors (NA for some rows).", "info"),
    ("zestimate", "z-score of estimate inside its study-item.", "info"),
    ("zadjustment", "z-score of adjustment inside its study-item.", "info"),
    ("zabsadjustment", "z-score of absadjustment inside its study-item.", "info"),
    ("zscore", "z-score of score inside its study-item.", "info"),
    ("outlier", "1 = flagged as outlier by the authors' rule (a z-score of 5 or more), 0 = not flagged, NA = no z-score could be computed.", "info"),
    ("precision", "How precise the answer was (coded by authors, 0-3).", "info"),
    ("nchar", "Number of characters in the answer.", "info"),
    ("precise", "TRUE/FALSE: did the person answer to a precise number?", "info"),
    ("preregistered", "0 = not preregistered, else a link or 'embargoed'.", "info"),
    ("preregtype", "Name of the preregistration form.", "info"),
    ("nationality", "Country of the sample. NA = missing (13%); the text 'not reported' = study gave no country (34%); a real country is in 52% of clean rows.", "info"),
    ("zsta", "Empty in every row of the raw file (all NA). Left out of out/opaq_clean.csv.", "skip"),
]
# remove the two placeholder rows above that were only used for layout
GUIDE = [g for g in GUIDE if g[1] != ""]
# one entry per real column, in file order
guide_map = {}
for name, desc, level in GUIDE:
    guide_map[name] = (desc, level)
guide_rows = [("(blank) -> row_id" if c == "" else c, guide_map[c][0], guide_map[c][1]) for c in header]

# ---- stats ----
n_rows = len(rows)
n_studies = len({x["reference_short"] for x in rows})
n_people = len({(x["reference_short"], x["participant_id"]) for x in rows})
n_items = len({x["anchoring_item"] for x in rows})
n_tv = sum(1 for x in rows if x["true_value"] not in ("NA", "", "NaN"))
n_est = sum(1 for x in rows if x["estimate"] not in ("NA", "", "NaN"))
n_score = sum(1 for x in rows if x["score"] not in ("NA", "", "NaN"))


def finite(x):
    try:
        return math.isfinite(float(x))
    except ValueError:
        return False


n_score_usable = sum(1 for x in rows if finite(x["score"]))
n_no_est = n_rows - n_est
n_items_tv = len({x["anchoring_item"] for x in rows if x["true_value"] not in ("NA", "", "NaN")})

# ---- workbook ----
wb = Workbook()
BLUE = "1F4E79"
LIGHT = "DCE6F1"
hdr_font = Font(bold=True, color="FFFFFF")
hdr_fill = PatternFill("solid", fgColor=BLUE)
sub_fill = PatternFill("solid", fgColor=LIGHT)
bold = Font(bold=True)
wrap = Alignment(wrap_text=True, vertical="top")


def style_header(ws, row, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = hdr_font
        cell.fill = hdr_fill
        cell.alignment = Alignment(wrap_text=True, vertical="center")


# Sheet 1: Read me
ws = wb.active
ws.title = "Read me"
lines = [
    ("OpAQ example data sheet", True),
    ("Source: The Open Anchoring Quest (OpAQ), item-level data file opaq_70a.csv", False),
    ("Download: https://osf.io/ygnvb/ (folder Datasets) or https://osf.io/download/s4zgw/", False),
    ("Paper: Röseler et al. (2022), Journal of Open Psychology Data, doi:10.5334/jopd.67", False),
    ("License: CC BY 4.0 (free to use with credit). Downloaded: 19 December 2026.", False),
    ("", False),
    ("Sheets in this file:", True),
    ("Example rows - 16 real rows from 3 studies. Nothing is made up.", False),
    ("Column guide - what each of the 40 columns means.", False),
    ("Dataset facts - counts from the full file.", False),
    ("", False),
    ("How to read one row:", True),
    ("One row = one answer (estimate) by one person, for one question (anchoring_item), with one anchor.", False),
    ("The score column turns the answer into a 0-1 number that can be compared across questions.", False),
    ("score = 1 means the answer landed on the true value. score = 0 means the answer stayed on the anchor.", False),
    ("", False),
    ("Warnings:", True),
    ("'NA' means missing, not zero.", False),
    ("The id column is not unique. Use row_id (first column of out/opaq_clean.csv) as the row key.", False),
    ("Some rows have no estimate or no true value. Count them before you filter.", False),
    ("The raw file has 40 columns. out/opaq_clean.csv has 39 (zsta is left out). Start with the 11 columns on the Example rows sheet.", False),
]
for i, (t, b) in enumerate(lines, start=1):
    cell = ws.cell(row=i, column=1, value=t)
    cell.font = Font(bold=b, size=14 if i == 1 else (12 if b else 11))
ws.column_dimensions["A"].width = 110

# Sheet 2: Example rows
ws = wb.create_sheet("Example rows")
ws.append(KEY)
style_header(ws, 1, len(KEY))
for x in example:
    ws.append([x[k] for k in KEY])
for r in range(2, len(example) + 2):
    ws.cell(row=r, column=10).number_format = "0.000"
    ws.cell(row=r, column=11).number_format = "0.000"
widths = {"id": 8, "reference_short": 30, "participant_id": 12, "anchoring_item": 38,
          "true_value": 11, "anchor": 10, "anchorhigh": 11, "estimate": 11,
          "adjustment": 11, "score": 9, "restr_score": 11}
for i, c in enumerate(KEY, start=1):
    ws.column_dimensions[get_column_letter(i)].width = widths[c]
ws.freeze_panes = "A2"

# Sheet 3: Column guide
ws = wb.create_sheet("Column guide")
ws.append(["#", "column", "plain meaning", "use"])
style_header(ws, 1, 4)
for i, (c, d, lvl) in enumerate(guide_rows, start=1):
    ws.append([i, c, d, {"core": "core - start here", "info": "study detail", "skip": "empty"}[lvl]])
for r in range(2, len(guide_rows) + 2):
    for c in range(1, 5):
        ws.cell(row=r, column=c).alignment = wrap
    if ws.cell(row=r, column=4).value.startswith("core"):
        for c in range(1, 5):
            ws.cell(row=r, column=c).fill = sub_fill
ws.column_dimensions["A"].width = 5
ws.column_dimensions["B"].width = 22
ws.column_dimensions["C"].width = 80
ws.column_dimensions["D"].width = 16
ws.freeze_panes = "A2"

# Sheet 4: Dataset facts
ws = wb.create_sheet("Dataset facts")
ws.append(["What", "Value", "Note"])
style_header(ws, 1, 3)
facts = [
    ("Data file", "opaq_70a.csv (latest item-level file)", "47 MB"),
    ("Rows (trials = one estimate each)", n_rows, ""),
    ("Studies (reference_short)", n_studies, "Paper says 96; this file has 95 labels"),
    ("People (study + participant_id)", n_people, ""),
    ("Anchoring items", n_items, "Paper text says 412"),
    ("Items with a true value", n_items_tv, ""),
    ("Rows with a true value", n_tv, f"{n_tv/n_rows:.0%} of rows"),
    ("Rows with an estimate", n_est, f"{n_no_est} rows ({n_no_est/n_rows:.0%}) have no estimate"),
    ("Rows with a score (usable for the project)", n_score_usable, f"{n_score_usable/n_rows:.0%} of rows. {n_score} rows have a non-missing score; 1,102 of these are Inf because anchor = true value."),
    ("", "", ""),
    ("Other files on OSF (https://osf.io/ygnvb/)", "", ""),
    ("opaq_results.xlsx (https://osf.io/g95hp/)", "Reliability + effect sizes per study", "96 studies; r for estimate, adjustment, score; Hedges g"),
    ("k745n", "Effect size per study and item", "Hedges g per item"),
    ("g95hp", "Reliabilities and effect sizes", "Same as opaq_results.xlsx"),
    ("Individual Datasets folder", "Links to the 74 original studies", "All inside the 'link' column too"),
    ("Item list", "https://osf.io/g95hp/ -> itemlist column", "Names of items in each study"),
    ("", "", ""),
    ("Reliability check from the paper (methods)", "", ""),
    ("inter-item r, estimate", ".126", "absolute .107, adjustment .154, restricted 0-1 .164, 0-1 score .131"),
    ("Cronbach alpha", "about 0 for 3 of 4 methods; best .15", "78 people, 17 items"),
    ("Threshold used for 'reliable'", "r = .30", ""),
]
for f in facts:
    ws.append(list(f))
for r in range(2, len(facts) + 2):
    ws.cell(row=r, column=1).alignment = wrap
    ws.cell(row=r, column=3).alignment = wrap
    if ws.cell(row=r, column=1).value and ws.cell(row=r, column=2).value == "" and ws.cell(row=r, column=3).value == "":
        ws.cell(row=r, column=1).font = bold
ws.column_dimensions["A"].width = 46
ws.column_dimensions["B"].width = 36
ws.column_dimensions["C"].width = 55

wb.save(OUT_XLSX)
print("wrote", OUT_XLSX, "and", OUT_CSV)
