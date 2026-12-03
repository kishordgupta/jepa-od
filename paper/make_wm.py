"""Table and figures of the revision's world-model controls and budget sweep (benchmarks/bench_tsb_wm.py).

Run from the repository root after the measures are in results/tsb_wm/metrics:  python paper/make_wm.py
Writes paper/tables/tab_controls.tex, paper/tables/tab_family_r.tex, paper/figures/sweep.pdf,
paper/figures/horizon.pdf and paper/figures/wm_data.csv (every number). The tests are those of
paper/revision_plan.md (family R, 38 tests, Holm).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'paper'))
import source_stats as ss  # noqa: E402

OUT = os.path.join(ROOT, 'paper')
COL = 3.35
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.6, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.edgecolor': '#666666', 'xtick.color': '#444444', 'ytick.color': '#444444',
    'axes.labelcolor': '#191919', 'text.color': '#191919', 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
GRID = dict(color='#e6e6e6', linewidth=0.5, zorder=0)
INK2 = '#666666'
BLUE, ORANGE, GREEN = '#257de0', '#f47230', '#00b894'   # slots 1-3 of the reference palette

# (folder, tag, score) of every configuration; the earlier runs are in results/tsb
WM = 'tsb_wm'
LARGE = 'd_model256+n_layers4+max_train_windows20000+batch_size256'
C = {
    ('lejepa', 'trained'): ('tsb', 'lejepa_trained_s42_semi', 'pred'),
    ('lejepa', 'e0'): ('tsb', 'lejepa_e0_s42_semi', 'pred'),
    ('lejepa', 'frozen'): (WM, 'lejepa-frozen_trained_s42_semi', 'pred'),
    ('lejepa', 'shuffle'): (WM, 'lejepa-shuffle_trained_s42_semi_win', 'pred'),
    ('lejepa', 'obs'): (WM, 'lejepa-obs_trained_s42_semi_win', 'pred'),
    ('lejepa', 'fc'): (WM, 'lejepa-fc_trained_s42_semi_win', 'pred'),
    ('lejepa', 'fc0'): (WM, 'lejepa-fc_e0_s42_semi_win', 'pred'),
    ('lewm', 'trained'): (WM, 'lewm_trained_s42_semi_win_roll', 'pred'),
    ('lewm', 'e0'): (WM, 'lewm_e0_s42_semi_win_roll', 'pred'),
    ('lewm', 'frozen'): (WM, 'lewm-frozen_trained_s42_semi_roll', 'pred'),
    ('lewm', 'shuffle'): (WM, 'lewm-shuffle_trained_s42_semi_win_roll', 'pred'),
    ('lewm', 'obs'): (WM, 'lewm-obs_trained_s42_semi_win_roll', 'pred'),
    ('lejepa', 'shuffle100'): (WM, 'lejepa-shuffle_e100_s42_semi_win', 'pred'),   # addendum (family R+)
    ('lejepa', 'frozen100'): (WM, 'lejepa-frozen_e100_s42_semi', 'pred'),
    ('lewm', 'roll'): (WM, 'lewm_trained_s42_semi_win_roll', 'rollmean'),
    ('lewm', 'tflate'): (WM, 'lewm_trained_s42_semi_win_roll', 'tflate'),
    ('lewm', 'roll0'): (WM, 'lewm_e0_s42_semi_win_roll', 'rollmean'),
    ('lewm', 'tflate0'): (WM, 'lewm_e0_s42_semi_win_roll', 'tflate'),
    ('lewm', 'obsroll'): (WM, 'lewm-obs_trained_s42_semi_win_roll', 'rollmean'),
    ('lewm', 'obstflate'): (WM, 'lewm-obs_trained_s42_semi_win_roll', 'tflate'),
    ('none', 'rawpatch'): ('tsb', 'rawpatch_s42_semi', 'embed'),
    ('none', 'rawwindow'): ('tsb', 'nonet_L100', 'mah_mean'),
    ('none', 'knn'): ('tsb', 'pyod_TimeSeriesOD-KNN', 'score'),
    ('none', 'lstmad'): ('tsb', 'pyod_LSTMAD', 'score'),
}
EPOCHS = (0, 1, 3, 10, 30, 100)
for v in ('lejepa', 'lewm'):
    for e in (1, 3, 30, 100):
        suffix = '_s42_semi_win' + ('_roll' if v == 'lewm' else '')
        for sc in ('pred', 'embed', 'window'):
            C[(v, 'e%d' % e, sc)] = (WM, '%s_e%d%s' % (v, e, suffix), sc)
    roll = '_roll' if v == 'lewm' else ''
    C[(v, 'L')] = (WM, '%s_trained_s42_semi_%s%s' % (v, LARGE, roll), 'pred')
    C[(v, 'L0')] = (WM, '%s_e0_s42_semi_%s%s' % (v, LARGE, roll), 'pred')
    C[(v, 'L30')] = (WM, '%s_e30_s42_semi_%s%s' % (v, LARGE, roll), 'pred')
    for sc in ('embed', 'window'):
        C[(v, 'trained', sc)] = (C[(v, 'trained')][0], C[(v, 'trained')][1] + ('_win' if v == 'lejepa' else ''), sc)
        C[(v, 'e0', sc)] = (C[(v, 'e0')][0], C[(v, 'e0')][1] + ('_win' if v == 'lejepa' else ''), sc)
for v in ('lejepa', 'lewm'):
    for e in (1, 3, 30, 100):
        C[(v, 'e%d' % e)] = C[(v, 'e%d' % e, 'pred')]
for h in range(1, 6):
    C[('lewm', 'roll%d' % h)] = (WM, 'lewm_trained_s42_semi_win_roll', 'roll%d' % h)
    C[('lewm', 'roll%d_0' % h)] = (WM, 'lewm_e0_s42_semi_win_roll', 'roll%d' % h)
    C[('lewm', 'obsroll%d' % h)] = (WM, 'lewm-obs_trained_s42_semi_win_roll', 'roll%d' % h)

for key, val in C.items():
    ss.CONF['|'.join(key)] = val
CACHE = {}


def get(key, suite):
    k = ('|'.join(key), suite)
    if k not in CACHE:
        CACHE[k] = ss.load('|'.join(key), suite)
    return CACHE[k]


def mean(key, suite):
    x = get(key, suite)
    return None if x is None else float(x.mean())


data = []          # every number, for the check of the text


def note(name, value, **kw):
    data.append(dict(name=name, value=value, **kw))
    return value


# ---- family R (paper/revision_plan.md) ------------------------------------------------------------------
FAMILY = []
for v in ('lejepa', 'lewm'):
    FAMILY += [('1', v, (v, 'trained'), (v, 'e0')), ('2', v, (v, 'trained'), (v, 'frozen')),
               ('3', v, (v, 'frozen'), (v, 'e0')), ('4', v, (v, 'trained'), (v, 'shuffle')),
               ('5', v, (v, 'trained'), (v, 'obs'))]
FAMILY += [('6', 'lejepa', ('lejepa', 'fc'), ('lejepa', 'trained')),
           ('7', 'lejepa', ('lejepa', 'fc'), ('lejepa', 'fc0')),
           ('8', 'lewm', ('lewm', 'roll'), ('lewm', 'tflate'))]
for v in ('lejepa', 'lewm'):
    FAMILY += [('9', v, (v, 'e100'), (v, 'trained')), ('10', v, (v, 'L'), (v, 'trained')),
               ('11', v, (v, 'L'), (v, 'L0'))]
def run_family(family, name, csv):
    """Paired Wilcoxon tests of ``family`` on M and U, Holm over all its planned tests, also while some are missing."""
    tests = []
    rng = np.random.default_rng(1)
    for num, v, a, b in family:
        for suite in ('M', 'U'):
            xa, xb = get(a, suite), get(b, suite)
            if xa is None or xb is None:
                tests.append(dict(num=num, recipe=v, a='|'.join(a), b='|'.join(b), suite=suite, missing=True))
                continue
            d = xa - xb.reindex(xa.index)
            src = d.index.map(ss.source)
            groups = [d[src == s].to_numpy() for s in sorted(set(src))]
            tests.append(dict(num=num, recipe=v, a='|'.join(a), b='|'.join(b), suite=suite, missing=False,
                              mean=float(d.mean()), better=int((d > 0).sum()), worse=int((d < 0).sum()),
                              p=float(wilcoxon(d[d != 0]).pvalue), ci_source=[float(c) for c in ss.boot_cluster(groups, rng)]))
    done = [t for t in tests if not t['missing']]
    order = sorted(range(len(done)), key=lambda i: done[i]['p'])
    m = len(tests)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * done[i]['p']))
        done[i]['p_holm'] = running
    for t in done:
        t['verdict'] = ('ahead' if t['mean'] > 0 else 'behind') if t['p_holm'] < 0.05 else 'not separated'
        print('%s%-2s %-6s %s %-18s vs %-18s %+.3f (%d/%d) p_holm=%.2g src CI [%+.3f, %+.3f] %s' % (
            name, t['num'], t['recipe'], t['suite'], t['a'], t['b'], t['mean'], t['better'], t['worse'],
            t['p_holm'], t['ci_source'][0], t['ci_source'][1], t['verdict']))
    print('family %s: %d of %d tests have their data' % (name, len(done), m))
    pd.DataFrame(tests).to_csv(os.path.join(OUT, 'figures', csv), index=False)
    return tests, done


tests, done = run_family(FAMILY, 'R', 'family_r.csv')
# family R+ (the addendum of paper/revision_plan.md): the controls of R2 and R4 after 100 epochs, masked recipe
FAMILY_PLUS = [('12', 'lejepa', ('lejepa', 'e100'), ('lejepa', 'shuffle100')),
               ('13', 'lejepa', ('lejepa', 'e100'), ('lejepa', 'frozen100'))]
tests_plus, done_plus = run_family(FAMILY_PLUS, 'R+', 'family_rplus.csv')
VERDICT = {(t['a'], t['b'], t['suite']): t for t in done + done_plus}


ARROW = {1: r'$^{\uparrow}$', -1: r'$^{\downarrow}$', 0: r'$^{\circ}$'}


def mark(key, ref, suite):
    """Arrow of the planned test between ``key`` and ``ref``, seen from ``key``: above, below, not separated."""
    k, r = '|'.join(key), '|'.join(ref)
    t, sign = VERDICT.get((k, r, suite)), 1
    if t is None:
        t, sign = VERDICT.get((r, k, suite)), -1
    if t is None:
        return ''
    return ARROW[0 if t['verdict'] == 'not separated' else sign * (1 if t['verdict'] == 'ahead' else -1)]


# ---- Table: the controls ---------------------------------------------------------------------------------
def cell(key, suite, ref=None):
    v = mean(key, suite)
    if v is None:
        return '--'
    note('|'.join(key), v, suite=suite)
    return '%.3f' % v + ('' if ref is None else mark(key, ref, suite))


rows = [
    ('trained, 10 epochs', 'trained', None),
    ('zero epochs (random network)', 'e0', 'trained'),
    ('frozen random encoder', 'frozen', 'trained'),
    ('trained on time-shuffled windows', 'shuffle', 'trained'),
    ('predicts observations', 'obs', 'trained'),
]
body = r'''\begin{tabular}{@{}lcccc@{}}
\toprule
 & \multicolumn{2}{c}{masked: \rc{lejepa}} & \multicolumn{2}{c}{next state: \rc{lewm}} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
surprise (\score{pred}) & M (200) & U (870) & M (200) & U (870) \\
\midrule
'''
for label, kind, ref in rows:
    cells = []
    for v in ('lejepa', 'lewm'):
        for suite in ('M', 'U'):
            cells.append(cell((v, kind), suite, None if ref is None else (v, ref)))
    body += label + ' & ' + ' & '.join(cells) + r' \\' + '\n'
body += r'\midrule' + '\n'
body += r'trained, 100 epochs & ' + ' & '.join(
    cell((v, 'e100'), s, (v, 'trained')) for v in ('lejepa', 'lewm') for s in ('M', 'U')) + r' \\' + '\n'
for label, kind in (('frozen random encoder', 'frozen100'), ('time-shuffled windows', 'shuffle100')):
    body += r'\quad %s & ' % label + ' & '.join(
        cell(('lejepa', kind), s, ('lejepa', 'e100')) for s in ('M', 'U')) + r' & & \\' + '\n'
body += r'\midrule' + '\n'
body += r'next-state mask (same network) & ' + ' & '.join(
    cell(('lejepa', 'fc'), s, ('lejepa', 'trained')) for s in ('M', 'U')) + r' & & \\' + '\n'
body += r'\quad zero epochs & ' + ' & '.join(cell(('lejepa', 'fc0'), s, ('lejepa', 'fc')) for s in ('M', 'U')) + \
    r' & & \\' + '\n'
body += r'open-loop rollout, 5 horizons & & & ' + ' & '.join(
    cell(('lewm', 'roll'), s, ('lewm', 'tflate')) for s in ('M', 'U')) + r' \\' + '\n'
body += r'\quad teacher forcing, same patches & & & ' + ' & '.join(
    cell(('lewm', 'tflate'), s) for s in ('M', 'U')) + r' \\' + '\n'
body += r'\midrule' + '\n'
for label, key in (('no network: Gaussian, raw patches', ('none', 'rawpatch')),
                   ('no network: Gaussian, raw windows', ('none', 'rawwindow')),
                   ('PyOD windowed KNN', ('none', 'knn'))):
    c = [cell(key, s) for s in ('M', 'U')]
    body += label + ' & ' + ' & '.join(c + c) + r' \\' + '\n'
body += r'''\bottomrule
\end{tabular}
'''
with open(os.path.join(OUT, 'tables', 'tab_controls.tex'), 'w') as f:
    f.write(body)

# ---- Appendix table: family R ----------------------------------------------------------------------------
LAB = {'trained': 'trained', 'e0': 'zero epochs', 'frozen': 'frozen encoder', 'shuffle': 'shuffled order',
       'obs': 'observation target', 'fc': 'next-state mask', 'fc0': 'next-state mask, 0 ep.',
       'roll': 'rollout', 'tflate': 'teacher forcing', 'e100': '100 epochs', 'L': 'large', 'L0': 'large, 0 ep.',
       'shuffle100': 'shuffled, 100 ep.', 'frozen100': 'frozen enc., 100 ep.'}
body = r'''\begin{tabular}{@{}rllrrrcl@{}}
\toprule
 & comparison $a$ vs.\ $b$ & set & $\bar a-\bar b$ & $+/-$ & $p_\text{Holm}$ & 95\% CI, sources & reading \\
\midrule
'''
for t in tests + [None] + tests_plus:
    if t is None:
        body += r'\midrule' + '\n' + r'\multicolumn{8}{@{}l}{addendum, family R+ (Holm over its 4 tests)} \\' + '\n'
        continue
    a, b = t['a'].split('|')[1], t['b'].split('|')[1]
    lab = r'\rc{%s}: %s vs.\ %s' % (t['recipe'], LAB[a], LAB[b])
    if t['missing']:
        body += r'%s & %s & %s & \multicolumn{5}{c}{(not run yet)} \\' % (t['num'], lab, t['suite']) + '\n'
        continue
    p = t['p_holm']
    body += r'%s & %s & %s & %+.3f & %d/%d & %s & [%+.3f, %+.3f] & %s \\' % (
        t['num'], lab, t['suite'], t['mean'], t['better'], t['worse'],
        '%.3f' % p if p >= 0.001 else r'$<$0.001', t['ci_source'][0], t['ci_source'][1], t['verdict']) + '\n'
body += r'''\bottomrule
\end{tabular}
'''
with open(os.path.join(OUT, 'tables', 'tab_family_r.tex'), 'w') as f:
    f.write(body)


# ---- Figure: budget and scale -----------------------------------------------------------------------------
def save(fig, name):
    fig.savefig(os.path.join(OUT, 'figures', name + '.pdf'))
    if os.environ.get('PREVIEW'):
        fig.savefig(os.path.join(os.environ['PREVIEW'], name + '.png'), dpi=250)
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=False)
xpos = {e: i for i, e in enumerate(EPOCHS)}
for ax, suite, title in zip(axes, ('M', 'U'), ('multivariate (200)', 'univariate (870)')):
    ax.grid(True, axis='y', **GRID)
    for v, colour, marker, lab in (('lejepa', BLUE, 'o', r'masked (lejepa)'), ('lewm', GREEN, '^', 'next state (lewm)')):
        for sc, ls, fill in (('pred', '-', colour), ('window', ':', 'white')):
            xs, ys = [], []
            for e in EPOCHS:
                key = (v, 'e0' if e == 0 else 'trained' if e == 10 else 'e%d' % e)
                if sc != 'pred':
                    key = key + (sc,)
                y = mean(key, suite)
                if y is not None:
                    xs.append(xpos[e]); ys.append(note('sweep|%s|%s|e%d' % (v, sc, e), y, suite=suite))
            if xs:
                ax.plot(xs, ys, ls=ls, color=colour, lw=1.0, marker=marker, ms=3.2, mfc=fill, mec=colour,
                        mew=0.8, zorder=3, label='%s, %s' % (lab, 'surprise' if sc == 'pred' else 'window score'))
        xs, ys = [], []
        for e, kind in ((0, 'L0'), (10, 'L'), (30, 'L30')):
            y = mean((v, kind), suite)
            if y is not None:
                xs.append(xpos[e]); ys.append(note('sweep|%s|large|e%d' % (v, e), y, suite=suite))
        if xs:
            ax.plot(xs, ys, ls='--', color=colour, lw=0.9, marker=marker, ms=4.5, mfc='none', mec=colour, mew=0.9,
                    zorder=3)
    for key, ls, lab in ((('none', 'rawpatch'), (0, (1, 1.5)), 'raw patches'),
                         (('none', 'rawwindow'), (0, (4, 2)), 'raw windows')):
        y = mean(key, suite)
        if y is not None:
            ax.axhline(note('ref|' + key[1], y, suite=suite), color=INK2, lw=0.7, ls=ls, zorder=2)
            if suite == 'M' and key[1] == 'rawwindow':   # the window scores sit on this line: label it below
                ax.text(2.0, y - 0.0015, lab, fontsize=5.8, color=INK2, va='top', ha='center')
            else:
                ax.text(len(EPOCHS) - 0.6, y, lab, fontsize=5.8, color=INK2, va='bottom', ha='right')
    ax.set_xticks(range(len(EPOCHS)))
    ax.set_xticklabels([str(e) for e in EPOCHS])
    ax.set_xlim(-0.3, len(EPOCHS) - 0.5)
    ax.set_xlabel('training epochs')
    ax.set_title(title, pad=3)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('mean VUS-PR')
h, lab = axes[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], ls='--', color=INK2, marker='o', mfc='none', mec=INK2, ms=4.5, lw=0.9))
lab.append('large network, surprise (dashed)')
fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=2, handlelength=2.2, columnspacing=1.0)
fig.subplots_adjust(wspace=0.32)
save(fig, 'sweep')

# ---- Figure: horizon of the open-loop surprise ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.6))
H = range(1, 6)
for ax, suite, title in zip(axes, ('M', 'U'), ('multivariate (200)', 'univariate (870)')):
    ax.grid(True, axis='y', **GRID)
    for kind, colour, marker, fill, lab in (('roll%d', GREEN, '^', GREEN, 'latent rollout, trained'),
                                            ('roll%d_0', GREEN, '^', 'white', 'latent rollout, zero epochs'),
                                            ('obsroll%d', ORANGE, 's', ORANGE, 'observation rollout, trained')):
        ys = [mean(('lewm', kind % h), suite) for h in H]
        if all(y is not None for y in ys):
            for h, y in zip(H, ys):
                note('horizon|%s|%d' % (kind % h, h), y, suite=suite)
            ax.plot(list(H), ys, color=colour, lw=1.0, marker=marker, ms=3.2, mfc=fill, mec=colour, mew=0.8,
                    label=lab, zorder=3)
    ax.set_xticks(list(H))
    ax.set_xlabel('horizon (patches of 10 steps)')
    ax.set_title(title, pad=3)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('mean VUS-PR')
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, handlelength=1.8, columnspacing=0.8)
fig.subplots_adjust(wspace=0.32)
save(fig, 'horizon')

pd.DataFrame(data).to_csv(os.path.join(OUT, 'figures', 'wm_data.csv'), index=False)
print('wrote tab_controls.tex, tab_family_r.tex, sweep.pdf, horizon.pdf, wm_data.csv')
