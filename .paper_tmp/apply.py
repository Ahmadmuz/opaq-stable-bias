from pathlib import Path

def replace(path, old, new):
    p = Path(path)
    t = p.read_text(encoding='utf-8')
    assert old in t, (path, old[:60])
    p.write_text(t.replace(old, new, 1), encoding='utf-8')

m = 'paper/MANUSCRIPT.md'
replace(m,
    'muzamel Tokhi\nIndependent researcher (secondary school student), Perth, Western Australia\n\n**Correspondence:** muzamel Tokhi, Perth, Western Australia (email to be added).',
    'Ahmad Muzamel Tokhi\nIndependent researcher (secondary school student), Perth, Western Australia\n\n**Correspondence:** Ahmad Muzamel Tokhi, Perth, Western Australia. Email: muzamela549@gmail.com')
replace(m, 'the first author had seen', 'the author had seen')
replace(m, 'muzamel Tokhi: Conceptualization', 'Ahmad Muzamel Tokhi: Conceptualization')

c = 'paper/COVER_LETTER.md'
replace(c,
    'muzamel Tokhi\nIndependent researcher (Year 11 student)\nPerth, Western Australia\nEmail: [to be added]',
    'Ahmad Muzamel Tokhi\nIndependent researcher (secondary school student), Perth, Western Australia\nEmail: muzamela549@gmail.com')

k = 'paper/CHECKLIST.md'
replace(k,
    "These cannot be completed by the agent in this chat because they need accounts,\nan email address, or a person's decision.\n\n1. **Email address and optional ORCID.** Add the corresponding email to the title\n   page (`paper/MANUSCRIPT.md` says \"email to be added\") and to\n   `paper/COVER_LETTER.md`. Add an ORCID if you have one.",
    "These cannot be completed by the agent in this chat because they need accounts\nor a person's decision.\n\n1. **Email address — DONE; ORCID — left out.** `muzamela549@gmail.com` is on the\n   title page of `paper/MANUSCRIPT.md` and in `paper/COVER_LETTER.md`. No ORCID\n   is listed.")
