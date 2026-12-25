# Submission checklist — Meta-Psychology, Original Article

Checked against the journal's About and Submissions pages on 25 December 2026:
https://open.lnu.se/index.php/metapsychology/about and
https://open.lnu.se/index.php/metapsychology/about/submissions

Status marks: **DONE** = present in the repository now; **TO-DO** = needs a human
or an account; **N/A** = does not apply.

## Venue requirements

| Requirement (journal wording) | Status | Where it is met / what is missing |
|---|---|---|
| Scope: meta-science, meta-analyses, replications, measurement critique | DONE | `paper/MANUSCRIPT.md` (Introduction, Discussion); `paper/VENUE.md` |
| Article type: Original Article (not Registered Report or Replication Report) | DONE | `paper/VENUE.md`; `paper/MANUSCRIPT.md` |
| No word limit stated on About/Submissions pages | DONE | `paper/VENUE.md`; manuscript is 3,720 words before references and 3,878 with references (counted by `paper/trace_numbers.py`) |
| APA style; tables embedded in the manuscript | DONE (content) / TO-DO (PDF) | `paper/MANUSCRIPT.md` has APA sections and three embedded Markdown tables; a human must convert it to a reader-friendly PDF or APA manuscript PDF for the preprint |
| OSF project page with data, code, materials, README, code book | TO-DO (human account) | Source data: https://osf.io/ygnvb/ (CC BY 4.0). Local code and README: `study/reanalysis.py`, `README.md`, `out/opaq_clean.csv`, `study/reanalysis_summary.txt`, `study/reanalysis_results.csv`. A human must create the OSF project and copy/link these files. |
| Pre-analysis plan / preregistration | TO-DO (human decision + email) | Plan exists at `study/PREREGISTRATION_STAGE1.md`, but it was written after seeing public data and is **not posted**. Email the editor about whether a posted preregistration is required. Do not claim it is preregistered. |
| Preprint on PsyArXiv (or another DOI service) with the required first-page statement | TO-DO (human account + upload) | Manuscript ready as `paper/MANUSCRIPT.md`. Required statement to put on the first page: "Submitted to *Meta-Psychology*. Participate in open peer review by sending an email to open.peer.reviewer@gmail.com. The full editorial process of all articles under review at Meta-Psychology can be found following this link: https://tinyurl.com/mp-submissions". |
| Submission form (serves as public cover letter, OSF badge request, preprint link) | TO-DO (human) | Draft at `paper/COVER_LETTER.md`; the journal's form template is on OSF at https://osf.io/t54ph/. The public submission form is not the same file as this draft; a human must fill it in. |
| Submit only the submission form through the Open Journal System (OJS) | TO-DO (human account) | No files submitted yet. Do not upload word-processing files at this stage. |
| Open data, well-documented code, open materials | DONE (local) / TO-DO (OSF copy) | `study/reanalysis.py`, `study/reanalysis_summary.txt`, `study/reanalysis_results.csv`, `out/opaq_clean.csv`; `paper/trace_numbers.py`. README needs an OSF link after the project exists. |
| Code easy to understand, commented, README included | DONE | `study/reanalysis.py`; `README.md` (has "Paper" section added). |
| APA JARS transparency | DONE (structure) / TO-DO (human check of JARS box) | `paper/MANUSCRIPT.md` reports sample, measures, exclusions, analysis, uncertainty, and limitations. The author should do a final JARS check against https://apastyle.apa.org/jars. |
| PRISMA for systematic reviews/meta-analyses | N/A | This is a secondary re-analysis, not a systematic review or meta-analysis; state this in the submission form. |
| COI and funding section at end | DONE | `paper/MANUSCRIPT.md`, "Conflict of Interest and Funding" |
| Author contributions at end, CRediT | DONE | `paper/MANUSCRIPT.md`, "Author Contributions" |
| Open peer review: preprint and public cover letter | ACKNOWLEDGED | `paper/VENUE.md`; `paper/COVER_LETTER.md` is written to be public. A human must accept non-anonymous public review. |
| No fee | DONE | Diamond open access; no payment needed (quoted in `paper/VENUE.md`). |
| AI use / author responsibility | DONE | `paper/MANUSCRIPT.md`, "Use of AI Tools". |

## Things that need a human

These cannot be completed by the agent in this chat because they need accounts,
an email address, or a person's decision.

1. **Email address and optional ORCID.** Add the corresponding email to the title
   page (`paper/MANUSCRIPT.md` says "email to be added") and to
   `paper/COVER_LETTER.md`. Add an ORCID if you have one.
2. **Email the editor about preregistration.** The About page says preregistration
   is encouraged but not mandatory; the Submissions page says studies with
   confirmatory questions must preregister. Ask whether a secondary analysis with
   a plan written after seeing the public data needs a posted preregistration.
   Use the contact address on the journal site. Keep the reply; if the answer is
   that a preregistration is required, use the Studia Psychologica fallback in
   `paper/VENUE.md`.
3. **OSF account and project page.** Create the project, upload or link data,
   code, outputs, README, and the pre-analysis plan. Put the OSF link in the
   submission form and in the manuscript's Open Practices Statement.
4. **PsyArXiv account and preprint.** Post the manuscript as a preprint with the
   required first-page statement quoted above. Put the DOI in the submission
   form and update the manuscript's Open Practices Statement with the link.
5. **OJS account and submission.** Fill in the journal's submission form, link
   the preprint and OSF page, and submit. The cover letter is public.
6. **Co-author or mentor letter.** Not required by the checked journal pages, and
   there is no co-author. If a teacher or mentor helps and makes a substantial
   contribution, decide authorship and CRediT with them before submission; a
   short mentor note is optional, not a journal requirement. Do not list a mentor
   who did not contribute.
7. **Ethics statement.** No new human participants were tested, and the OpAQ data
   are public and de-identified under CC BY 4.0. The manuscript has an Ethics
   Statement saying this. There is no ethics approval number. If the editor asks
   for an institutional statement, confirm that this was an independent secondary
   analysis of public data; do not invent an approval.
8. **PDF formatting.** Convert `paper/MANUSCRIPT.md` to the preprint PDF with
   tables embedded. A human must check the PDF before posting it on PsyArXiv.
9. **Final proofread and JARS check.** Read the manuscript once as a whole and
   check the JARS items. Re-run `python3 paper/trace_numbers.py` after any edit.
10. **Final decision to submit.** Nothing is posted, submitted, or sent. The
    author makes the final call and presses submit.

## Checks run before hand-off

- `python3 paper/trace_numbers.py` — run from the repo root. See the report in
  `paper/trace_numbers_report.txt`; the final result is reported with this
  package.
- The existing Stage 1 results were not edited. `study/` files are unchanged.
- `README.md` gained one "Paper" section; logged in
  `referee/report-changelog-2026-12-25.md`.
