"""Figures of the paper, computed from the stored results of the repository.

Run from the repository root:  python paper/make_figures.py
Writes paper/figures/*.pdf and paper/figures/figure_data.csv (every plotted value).
"""
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'paper', 'figures')
os.makedirs(OUT, exist_ok=True)

COL = 3.35          # one column of the two-column layout, inches
FULL = 6.9          # both columns

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444',
    'axes.labelcolor': '#191919', 'text.color': '#191919', 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
GRID = dict(color='#e6e6e6', linewidth=0.5, zorder=0)
INK, INK2 = '#191919', '#666666'

# categorical slots 1-4 of the validated reference palette, in fixed order; a marker shape per family
# carries the identity as well, so the figures read in grey print
FAMILY = {
    'S': ('S: shared encoder + regulariser', '#257de0', 'o'),
    'E': ('E: EMA or frozen teacher', '#f47230', 's'),
    'N': ('N: next-patch prediction, no masks', '#00b894', '^'),
    'C': ('C: codebook targets', '#f2a600', 'D'),
}
ORDER = [('lejepa', 'S'), ('vicreg', 'S'), ('kerjepa', 'S'), ('lpjepa', 'S'), ('lambdajepa', 'S'),
         ('ijepa', 'E'), ('tsjepa', 'E'), ('tjepa', 'E'), ('vjepa', 'E'), ('vjepa21', 'E'), ('cjepa', 'E'),
         ('sjepa', 'E'), ('salt', 'E'), ('njepa', 'E'), ('gmmjepa', 'E'), ('variational', 'E'),
         ('phijepa', 'E'), ('ststjepa', 'E'), ('harjepa', 'E'),
         ('lenepa', 'N'), ('lewm', 'N'), ('subjepa', 'N'), ('straight', 'N'), ('motionjepa', 'N'),
         ('hepa', 'N'), ('cfjepa', 'N'), ('scjepa', 'C')]
FAM = dict(ORDER)
# the masking versions whose prediction targets are not normalised (REPORT.md Sections 7.8 and 7.11)
NOT_NORMALISED = {'lejepa', 'vicreg', 'kerjepa', 'lpjepa', 'lambdajepa', 'ststjepa', 'harjepa'}
rows = []          # every plotted value, for the check of the paper's numbers


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    if os.environ.get('PREVIEW'):          # a raster copy, only to look at
        fig.savefig(os.path.join(os.environ['PREVIEW'], name + '.png'), dpi=250)
    plt.close(fig)


def keep(fig, name, **values):
    for k, v in values.items():
        rows.append(dict(figure=name, key=k, value=v))


# ---- data ----------------------------------------------------------------------------------------------
lb = pd.read_csv(os.path.join(ROOT, 'results', 'leaderboard', 'tsb_nine_measures.csv'))


def vus(version, training, score, lst):
    x = lb[(lb.version == version) & (lb.training == training) & (lb.score == score) & (lb.list == lst)]
    assert len(x) == 1, (version, training, score, lst, len(x))
    return float(x['VUS-PR'].iloc[0])


def md_table(path, heading):
    lines = open(os.path.join(ROOT, path)).read().split('\n')
    i = next(k for k, l in enumerate(lines) if l.startswith(heading))
    while not lines[i].startswith('|'):
        i += 1
    out = []
    for l in lines[i:]:
        if not l.startswith('|'):
            break
        out.append([c.strip() for c in l.strip().strip('|').split('|')])
    return out[0], out[2:]


# ---- Figure 2: the 27 versions on the two sets ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(COL, 2.75))
ax.grid(**GRID)
for v, f in ORDER:
    x, y = vus(v, 'trained', 'pred', 'M-all'), vus(v, 'trained', 'pred', 'U-all')
    keep(fig, 'versions', **{f'{v} M': x, f'{v} U': y})
    label, color, marker = FAMILY[f]
    ax.scatter(x, y, s=22, marker=marker, color=color, edgecolor='white', linewidth=0.6, zorder=3)
ux, uy = vus('lejepa', 'untrained', 'pred', 'M-all'), vus('lejepa', 'untrained', 'pred', 'U-all')
ax.scatter(ux, uy, s=22, marker='o', facecolor='white', edgecolor=FAMILY['S'][1], linewidth=0.9, zorder=3)
refs = [('no network, raw patches', vus('no network (raw patches)', '-', 'embed', 'M-all'),
         vus('no network (raw patches)', '-', 'embed', 'U-all'), '*', 46),
        ('no network, raw windows', vus('no network (raw windows)', '-', 'mah_mean', 'M-all'),
         vus('no network (raw windows)', '-', 'mah_mean', 'U-all'), 'P', 30),
        ('PyOD windowed KNN', vus('PyOD TimeSeriesOD-KNN', '-', 'score', 'M-all'),
         vus('PyOD TimeSeriesOD-KNN', '-', 'score', 'U-all'), 'X', 30),
        ('default, score window', vus('lejepa 0.6.0', '-', 'window', 'M-all'),
         vus('lejepa 0.6.0', '-', 'window', 'U-all'), 'h', 30)]
for name, x, y, m, s in refs:
    keep(fig, 'versions', **{f'{name} M': x, f'{name} U': y})
    ax.scatter(x, y, s=s, marker=m, color=INK, edgecolor='white', linewidth=0.4, zorder=4)
LABELS = { 'vicreg': (4, 2, None), 'lewm': (-3, 5, None),
          'straight': (4, -2, None), 'hepa': (4, -2, None), 'lenepa': (4, 0, None), 'scjepa': (4, 0, None),
          'ijepa': (4, -6, None), 'cfjepa': (-30, -4, None)}
for v, (dx, dy, text) in LABELS.items():
    ax.annotate(text or v, (vus(v, 'trained', 'pred', 'M-all'), vus(v, 'trained', 'pred', 'U-all')),
                xytext=(dx, dy), textcoords='offset points', fontsize=6.3, color=INK2)
ARROW = dict(arrowstyle='-', color='#999999', linewidth=0.5, shrinkA=1, shrinkB=3)
ax.annotate('lejepa (default), trained', (vus('lejepa', 'trained', 'pred', 'M-all'), vus('lejepa', 'trained', 'pred', 'U-all')),
            xytext=(0.375, 0.205), fontsize=6.3, color=INK2, arrowprops=ARROW)
ax.annotate('lejepa (default), untrained', (ux, uy), xytext=(0.375, 0.175), fontsize=6.3, color=INK2, arrowprops=ARROW)
for name, x, y, m, s in refs:
    off = {'no network, raw patches': (-84, -2), 'no network, raw windows': (-74, 4),
           'PyOD windowed KNN': (-28, -10), 'default, score window': (-70, -9)}[name]
    ax.annotate(name, (x, y), xytext=off, textcoords='offset points', fontsize=6.3, color=INK)
ax.set_xlabel('mean VUS-PR, 200 multivariate series')
ax.set_ylabel('mean VUS-PR, 870 univariate series')
handles = [plt.Line2D([], [], marker=FAMILY[f][2], color=FAMILY[f][1], linestyle='', markersize=4.5,
                      markeredgecolor='white', markeredgewidth=0.5, label=FAMILY[f][0]) for f in 'SENC']
ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 0.86), handletextpad=0.2, borderaxespad=0.2,
          labelspacing=0.25)
ax.set_xlim(0.11, 0.50)
ax.set_ylim(0.11, 0.55)
save(fig, 'versions')

# ---- Figure 3: trained against untrained, every version --------------------------------------------------
CONTROL = {'subjepa': 'lewm', 'straight': 'lewm', 'motionjepa': 'lewm'}
fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.0), sharey=True)
order = sorted([v for v, _ in ORDER], key=lambda v: vus(v, 'trained', 'pred', 'U-all'))
for ax, lst, title in zip(axes, ('M-all', 'U-all'), ('200 multivariate series', '870 univariate series')):
    ax.grid(axis='x', **GRID)
    for i, v in enumerate(order):
        t = vus(v, 'trained', 'pred', lst)
        u = vus(CONTROL.get(v, v), 'untrained', 'pred', lst)
        keep(fig, 'training', **{f'{v} {lst} trained': t, f'{v} {lst} untrained': u})
        color, marker = FAMILY[FAM[v]][1], FAMILY[FAM[v]][2]
        ax.plot([u, t], [i, i], color='#bbbbbb', linewidth=1.0, zorder=1)
        ax.scatter(u, i, s=14, marker=marker, facecolor='white', edgecolor=color, linewidth=0.8, zorder=2)
        ax.scatter(t, i, s=16, marker=marker, color=color, edgecolor='white', linewidth=0.5, zorder=3)
    raw = vus('no network (raw patches)', '-', 'embed', lst)
    ax.axvline(vus('lejepa', 'trained', 'pred', lst), color=FAMILY['S'][1], linewidth=0.7, linestyle=':', zorder=0)
    ax.set_title(title, loc='left')
    ax.set_xlabel('mean VUS-PR of the score pred')
    ax.set_xlim(0.0, 0.47)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels(order, fontsize=6.5)
handles = [plt.Line2D([], [], marker='o', color='#888888', linestyle='', markersize=4, label='trained'),
           plt.Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor='#888888', linestyle='',
                      markersize=4, label='same network, zero epochs'),
           plt.Line2D([], [], color=FAMILY['S'][1], linestyle=':', linewidth=0.8, label='default, trained')]
handles += [plt.Line2D([], [], marker=FAMILY[f][2], color=FAMILY[f][1], linestyle='', markersize=4,
                       label=FAMILY[f][0].split(':')[0]) for f in 'SENC']
axes[1].legend(handles=handles, loc='lower right', handletextpad=0.2, labelspacing=0.25)
fig.tight_layout(w_pad=0.8)
save(fig, 'training')

# ---- Figure 4: the unit that is scored, by kind of series ------------------------------------------------
_, m_rows = md_table('results/tsb_window_tables.md', '#### Mean VUS-PR by kind of series, multivariate series')
_, u_rows = md_table('results/tsb_window_tables.md', '#### Mean VUS-PR by kind of series, univariate series')
mh, uh = ['ECG (49)', 'other (151)', 'all (200)'], ['ECG (37)', 'UCR (228)', 'YAHOO (259)', 'other (346)', 'all (870)']


def pick(table, key):
    hit = [r for r in table if r[0] == key]
    assert len(hit) == 1, key
    return [float(x) for x in hit[0][1:]]


GROUPS = [('multivariate\nECG (49)', 'M', 0), ('multivariate\nother (151)', 'M', 1), ('univariate\nECG (37)', 'U', 0),
          ('univariate\nUCR (228)', 'U', 1), ('univariate\nYAHOO (259)', 'U', 2), ('univariate\nother (346)', 'U', 3)]
BARS = [('pred (token)', 'A: defaults, trained, `pred`', '#b6d5f8'),
        ('embed (token)', 'A: defaults, trained, `embed`', '#6aabf1'),
        ('window', 'A: defaults, trained, `window`', '#2370cd'),
        ('multiscale', 'A: defaults, trained, `multiscale`', '#0e3d7e')]
MARKS = [('no network, raw windows', 'no network: raw windows of 100, Gaussian (Section 7.15)', 'P'),
         ('no network, raw patches', 'no network: raw patches of 10, Gaussian (Section 7.9)', '*'),
         ('PyOD windowed KNN', 'PyOD `TimeSeriesOD` + `KNN`', 'X')]
fig, ax = plt.subplots(figsize=(FULL, 2.05))
ax.grid(axis='y', **GRID)
w = 0.17
for g, (glabel, s, k) in enumerate(GROUPS):
    table = m_rows if s == 'M' else u_rows
    for b, (blabel, key, color) in enumerate(BARS):
        val = pick(table, key)[k]
        keep(fig, 'unit', **{f'{glabel.replace(chr(10), " ")} {blabel}': val})
        ax.bar(g + (b - 1.5) * w, val, width=w - 0.025, color=color, zorder=2, label=blabel if g == 0 else None)
    for j, (mlabel, key, marker) in enumerate(MARKS):
        val = pick(table, key)[k]
        keep(fig, 'unit', **{f'{glabel.replace(chr(10), " ")} {mlabel}': val})
        ax.scatter(g + 0.41 + 0.085 * j, val, marker=marker, s=24 if marker != '*' else 34, color=INK, edgecolor='white',
                   linewidth=0.4, zorder=4, label=mlabel if g == 0 else None)
ax.set_xticks(range(len(GROUPS)))
ax.set_xticklabels([g[0] for g in GROUPS])
ax.set_xlim(-0.55, len(GROUPS) - 0.35)
ax.set_ylabel('mean VUS-PR')
ax.set_ylim(0, 0.88)
h, l = ax.get_legend_handles_labels()
first = [l.index(b[0]) for b in BARS] + [l.index(m[0]) for m in MARKS]
ax.legend([h[i] for i in first], [l[i] for i in first], ncol=7, loc='upper left', bbox_to_anchor=(0, 1.16),
          handletextpad=0.3, columnspacing=0.9)
save(fig, 'unit')

# ---- Figure 5: SKAB against the synthetic series ---------------------------------------------------------
small = {}
_, t16 = md_table('results/ts_versions_tables.md', '#### All sixteen versions of `TSJEPAOD`')
for r in t16:
    small.setdefault(r[1], {})[r[0]] = float(r[2].split(' / ')[0])
for path in ('results/tsb_more_tables.md', 'results/tsb_scjepa_tables.md'):
    head, t = md_table(path, '#### Small benchmarks (protocol of Section 7.8, 5 seeds)')
    for r in t:
        name = r[0].replace(' (default)', '')
        if ' ' in name:
            continue
        small.setdefault(name, {})['synthetic'] = float(r[1].split(' / ')[0])
        small[name]['SKAB'] = float(r[4].split(' / ')[0])
assert set(small) == set(FAM)
fig, ax = plt.subplots(figsize=(COL, 2.55))
ax.grid(**GRID)
CLASSES = [('targets not normalised (S, ststjepa, harjepa)', '#257de0', 'o',
            lambda v: v in NOT_NORMALISED),
           ('normalised targets (other E)', '#f47230', 's', lambda v: FAM[v] == 'E' and v not in NOT_NORMALISED),
           ('next-patch prediction (N)', '#00b894', '^', lambda v: FAM[v] == 'N'),
           ('codebook targets (C)', '#f2a600', 'D', lambda v: FAM[v] == 'C')]
for label, color, marker, test in CLASSES:
    vs = [v for v in small if test(v)]
    xs = [small[v]['synthetic'] for v in vs]
    ys = [small[v]['SKAB'] for v in vs]
    for v, x, y in zip(vs, xs, ys):
        keep(fig, 'skab', **{f'{v} synthetic': x, f'{v} SKAB': y})
    ax.scatter(xs, ys, s=20, marker=marker, color=color, edgecolor='white', linewidth=0.5, zorder=3, label=label)
for v, (dx, dy) in {'lejepa': (-8, 5), 'scjepa': (4, -2), 'cfjepa': (4, -2), 'lenepa': (4, -1),
                    'straight': (4, -2), 'tjepa': (4, -2)}.items():
    ax.annotate(v, (small[v]['synthetic'], small[v]['SKAB']), xytext=(dx, dy), textcoords='offset points',
                fontsize=6.3, color=INK2)
ax.axhline(0.5, color='#999999', linewidth=0.6, linestyle='--', zorder=1)
ax.text(0.962, 0.51, 'chance', fontsize=6.3, color=INK2, ha='right')
ax.set_xlabel('ROC-AUC, synthetic series (15), score pred')
ax.set_ylabel('ROC-AUC, SKAB (16 files), score pred')
ax.set_xlim(0.745, 0.965)
ax.set_ylim(0.15, 0.92)
ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.2, labelspacing=0.25,
          columnspacing=0.6, borderaxespad=0.1)
save(fig, 'skab')

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'figure_data.csv'), index=False, float_format='%.4f')
print('figures written:', sorted(f for f in os.listdir(OUT) if f.endswith('.pdf')), '| values:', len(rows))
