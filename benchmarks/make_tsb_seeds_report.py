"""Section 7.20 of REPORT.md and results/tsb_seeds_report.md from the narrative and the tables.

The tables are those that ``make_tsb_seeds_tables.py`` wrote into results/tsb_seeds_tables.md; that script was
committed before any measure of the new runs existed and is not changed by the report. This script only puts
the hand-written narrative (results/tsb_seeds_narrative.md) and a selection of those tables together.

Usage: python benchmarks/make_tsb_seeds_report.py
"""
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = os.path.join(ROOT, 'results')

# The sections of the tables file that go into the report, in this order; the others stay in the tables file.
KEEP = ['The planned tests: counts',
        'Are the readings of seed 42 repeated?',
        'The order of the 37 versions between seeds',
        'Leaderboard, multivariate (200 series)',
        'Leaderboard, univariate (870 series)']

HEAD = '''# All 37 versions of `TSJEPAOD` with two more seeds on all of TSB-AD

This is Section 7.20 of `REPORT.md` as a document of its own. The tests were fixed in `results/tsb_seeds_plan.md`
before the runs. The default version is `lejepa`; a zero-epoch control is the same network without training.

'''


def sections(text):
    """The '## ' sections of the tables file by title, with their headings moved two levels down."""
    out, title, lines = {}, None, []
    for line in text.splitlines():
        if line.startswith('## '):
            if title is not None:
                out[title] = '\n'.join(lines).strip()
            title, lines = line[3:].strip(), ['#### ' + line[3:].strip()]
        elif title is not None:
            lines.append('##' + line if line.startswith('### ') else line)
    if title is not None:
        out[title] = '\n'.join(lines).strip()
    return out


narrative = open(os.path.join(R, 'tsb_seeds_narrative.md'), encoding='utf-8').read().strip()
secs = sections(open(os.path.join(R, 'tsb_seeds_tables.md'), encoding='utf-8').read())
missing = [k for k in KEEP if k not in secs]
assert not missing, missing
tables = '\n\n'.join(secs[k] for k in KEEP)

open(os.path.join(R, 'tsb_seeds_report.md'), 'w', encoding='utf-8').write(HEAD + narrative + '\n\n' + tables + '\n')
print('written: results/tsb_seeds_report.md')

rp = os.path.join(ROOT, 'REPORT.md')
rep = open(rp, encoding='utf-8').read()
B, E = '<!-- SEEDS:BEGIN -->', '<!-- SEEDS:END -->'
if B in rep and E in rep:
    rep = rep[:rep.index(B) + len(B)] + '\n\n' + narrative + '\n\n' + tables + '\n\n' + rep[rep.index(E):]
    open(rp, 'w', encoding='utf-8').write(rep)
    print('REPORT.md section 7.20 refreshed')
else:
    print('REPORT.md has no SEEDS markers: section not written')
