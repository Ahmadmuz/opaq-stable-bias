from pathlib import Path

README_SECTION = '''## Paper

This folder contains the submission package for the Stage 1 re-analysis:

- `paper/MANUSCRIPT.md` — the manuscript, written for *Meta-Psychology* as an Original Article.
- `paper/VENUE.md` — the venue choice, checked facts and quotes, and the next-best fallback.
- `paper/COVER_LETTER.md` — the cover letter and public submission-form draft.
- `paper/CHECKLIST.md` — venue requirements, done/to-do marks, and the human steps (accounts, preprint, submission, email to the editor).
- `paper/trace_numbers.py` — checks every number in the manuscript against `out/` or `study/`; writes `paper/trace_numbers_report.txt`.

Run the number check from the repo root:

```
python3 paper/trace_numbers.py
```

The Stage 1 analysis itself is in `study/` (start with `study/REANALYSIS_REPORT.md` and `study/PREREGISTRATION_STAGE1.md`). The two-wave Stage 2 study has no manuscript; it needs a mentor and new data, and it has not started.

'''

CHANGELOG_ENTRY = '''## Entry — 25 December 2026 (publication package)

- Built the publication package in a new `paper/` folder:
  `MANUSCRIPT.md`, `VENUE.md`, `COVER_LETTER.md`, `CHECKLIST.md`,
  `trace_numbers.py`, and the generated `trace_numbers_report.txt`.
- Added one short "Paper" section to `README.md` that points to `paper/`.
- No file in `data/`, `scripts/`, `out/` or the existing `study/` results
  was changed. No new data were collected. No account was created, and
  nothing was posted or submitted.
- `python3 paper/trace_numbers.py` was run after the edits; the result is
  in `paper/trace_numbers_report.txt` and is reported with the package.
'''

def main():
    p = Path('README.md')
    t = p.read_text(encoding='utf-8')
    if '## Paper' not in t:
        assert '## Data credit' in t
        t = t.replace('## Data credit', README_SECTION + '## Data credit', 1)
        p.write_text(t, encoding='utf-8')
    c = Path('referee/report-changelog-2026-12-25.md')
    ct = c.read_text(encoding='utf-8')
    if 'publication package' not in ct:
        ct = ct.rstrip() + '\n\n' + CHANGELOG_ENTRY
        c.write_text(ct, encoding='utf-8')

if __name__ == '__main__':
    main()
