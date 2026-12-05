"""Figures drawn specially for the final report (project timeline)."""
import os
import datetime as dt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'final')
os.makedirs(OUT, exist_ok=True)


def timeline():
    ev = [
        (dt.date(2026, 9, 6), 'Sem 7 brief Rev 2 (metric and window corrections)', 'ml'),
        (dt.date(2026, 9, 7), 'Rev A hardware verification (LTspice + analytical model)', 'hw'),
        (dt.date(2026, 10, 9), 'Tasks 9–14: literature table, test protocol, architecture, diagrams, design files, simulation', 'doc'),
        (dt.date(2026, 10, 16), 'Tasks 15–19: firmware core, PCB and UI, storage, integration, casing', 'sw'),
        (dt.date(2026, 10, 24), 'Tasks 20–31 built: prototype, raw data, results, literature analysis, paper, manual, final demo', 'doc'),
        (dt.date(2026, 10, 28), 'ESP32 proof-of-concept bench work starts (28–31 Oct)', 'hw'),
        (dt.date(2026, 11, 17), 'Proof-of-concept technical report', 'doc'),
        (dt.date(2026, 11, 19), 'Final project report', 'doc'),
    ]
    col = {'ml': '#2E75B6', 'hw': '#C55A11', 'sw': '#548235', 'doc': '#7F3F98'}
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.axhline(0, color='#555', lw=1.5)
    ys = [1.0, -1.0, 2.0, -1.8, 0.9, -0.9, 1.0, -1.0]
    import textwrap
    for (d, txt, k), y in zip(ev, ys):
        txt = chr(10).join(textwrap.wrap(txt, 34))
        ax.plot([d, d], [0, y * 0.82], color=col[k], lw=1.2)
        ax.scatter([d], [0], s=55, color=col[k], zorder=3)
        ax.text(d, y * 0.86, f"{d.strftime('%d %b')}\n{txt}", ha='center', va='bottom' if y > 0 else 'top', fontsize=6.8,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=col[k], lw=0.9))
    ax.set_ylim(-2.7, 2.7)
    ax.set_xlim(dt.date(2026, 8, 28), dt.date(2026, 11, 28))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
    ax.get_yaxis().set_visible(False)
    for sp in ('left', 'right', 'top'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_position(('data', 0))
    ax.tick_params(axis='x', labelsize=8, pad=4)
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=col['ml'], label='machine learning'), mp.Patch(color=col['hw'], label='hardware'),
                       mp.Patch(color=col['sw'], label='firmware / software'), mp.Patch(color=col['doc'], label='documentation, tests, results')],
              loc='lower left', fontsize=7, ncol=4, frameon=False, bbox_to_anchor=(0.0, -0.02))
    fig.tight_layout()
    path = os.path.join(OUT, 'fig_timeline.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


if __name__ == '__main__':
    print(timeline())


def _style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis='y', alpha=0.25)
    ax.tick_params(labelsize=8)


def arms_fig():
    import numpy as np
    arms = ['A  63 f\nGAP', 'B  192 f\nGAP', 'C  192 f\nGAP+GMP', 'D  256 f\nGAP']
    off, off_sd = [46.65, 53.86, 49.67, 46.54], [7.07, 0.34, 3.27, 3.37]
    mac, mac_sd = [59.24, 63.26, 62.27, 61.72], [1.42, 1.36, 3.04, 2.26]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(x - 0.19, off, 0.36, yerr=off_sd, capsize=3, color='#2E75B6', label='official ICBHI score')
    ax.bar(x + 0.19, mac, 0.36, yerr=mac_sd, capsize=3, color='#A5A5A5', label='macro one-vs-rest score')
    ax.scatter([-0.19] * 3, [54.12, 48.67, 37.16], color='#C00000', s=14, zorder=4, label='Arm A individual seeds')
    ax.axhline(50, color='#555', ls=':', lw=1)
    ax.text(3.55, 50.4, '50 % floor', fontsize=7, ha='right', color='#555')
    ax.set_xticks(x); ax.set_xticklabels(arms, fontsize=8)
    ax.set_ylabel('score [%] (mean \u00b1 SD, 3 seeds)', fontsize=8)
    ax.set_ylim(30, 72)
    _style(ax)
    ax.legend(fontsize=7, loc='upper left', ncol=3, frameon=False)
    fig.tight_layout()
    p = os.path.join(OUT, 'fig_arms.png'); fig.savefig(p, dpi=200); plt.close(fig); return p


def retention_fig():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={'width_ratios': [1.2, 1]})
    cls = ['Normal', 'Wheeze', 'Crackle', 'Both']
    v = [41.7, 40.6, 31.7, 31.3]
    a1.bar(cls, v, color=['#548235', '#2E75B6', '#C55A11', '#7F3F98'])
    for i, y in enumerate(v):
        a1.text(i, y + 1, f'{y:.1f}', ha='center', fontsize=8)
    a1.set_ylabel('median share of the cycle seen [%]', fontsize=8); a1.set_ylim(0, 60)
    a1.set_title('63-frame window', fontsize=8.5)
    _style(a1)
    fr = [63, 192, 256]; cov = [38.1, 92.9, 98.6]
    a2.plot(fr, cov, 'o-', color='#C00000')
    for f, c in zip(fr, cov):
        a2.text(f, c + 3, f'{c:.1f} %', ha='center', fontsize=8)
    a2.set_xlabel('window length [frames, hop 256]', fontsize=8); a2.set_ylabel('mean audio covered [%]', fontsize=8)
    a2.set_ylim(0, 115); a2.set_xticks(fr)
    a2.set_title('recovery with window length', fontsize=8.5)
    _style(a2)
    fig.tight_layout()
    p = os.path.join(OUT, 'fig_retention.png'); fig.savefig(p, dpi=200); plt.close(fig); return p


def metric_fig():
    import numpy as np
    names = ['Sem 6\nreference', 'SpecAugment\n(Exp 10)', 'Two-way\nensemble', 'Arm A\n(63 f, n=3)', 'Arm B\n(192 f, n=3)']
    mac = [62.26, 61.03, 63.83, 59.24, 63.26]
    off = [50.53, 44.90, 55.66, 46.65, 53.86]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(x - 0.19, mac, 0.36, color='#A5A5A5', label='macro one-vs-rest')
    ax.bar(x + 0.19, off, 0.36, color='#2E75B6', label='official ICBHI')
    for i in range(5):
        ax.text(x[i] + 0.19, off[i] + 0.6, f'{off[i]:.1f}', ha='center', fontsize=7)
        ax.text(x[i] - 0.19, mac[i] + 0.6, f'{mac[i]:.1f}', ha='center', fontsize=7)
    ax.axhline(50, color='#C00000', ls=':', lw=1)
    ax.text(4.5, 50.5, '50 % floor', fontsize=7, ha='right', color='#C00000')
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(35, 70); ax.set_ylabel('score [%]', fontsize=8)
    _style(ax); ax.legend(fontsize=7, frameon=False, loc='upper left', ncol=2)
    fig.tight_layout()
    p = os.path.join(OUT, 'fig_metric.png'); fig.savefig(p, dpi=200); plt.close(fig); return p


def lit_year_fig():
    """Official-split Score of the 18 papers (Task 9 table) against publication year."""
    import t09_data as T
    pts = []
    for row in T.R:
        if row['flags'].get('official') and T.reported(row['score']):
            try:
                sc = float(str(row['score']).split()[0].replace('±', ''))
            except ValueError:
                continue
            pre = row['pre']
            grp = 'scratch' if pre == 'none' else ('pre' if T.reported(pre) else 'nr')
            pts.append((row['year'], sc, grp, row['author'].split(',')[0].split(' ')[0]))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    col = {'scratch': '#2E75B6', 'pre': '#C55A11', 'nr': '#7F7F7F'}
    lab = {'scratch': 'trained from scratch', 'pre': 'pre-trained (ImageNet, AudioSet, LAION)', 'nr': 'pre-training not reported'}
    import random
    random.seed(3)
    for g in ('scratch', 'pre', 'nr'):
        xs = [p[0] + random.uniform(-0.18, 0.18) for p in pts if p[2] == g]
        ys = [p[1] for p in pts if p[2] == g]
        if xs:
            ax.scatter(xs, ys, s=28, color=col[g], label=f'{lab[g]} (n = {len(xs)})', zorder=3)
    ax.scatter([2026.25], [53.86], marker='*', s=130, color='#548235', zorder=4, label='PulmoScan Arm B (validation)')
    ax.axhline(50, color='#C00000', ls=':', lw=1)
    ax.text(2019.3, 50.4, '50 % floor (all-Normal predictor)', fontsize=7, color='#C00000')
    ax.set_xlabel('year', fontsize=8); ax.set_ylabel('official ICBHI score [%]', fontsize=8)
    ax.set_xticks(range(2019, 2027)); ax.set_ylim(44, 66)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    fig.tight_layout()
    p = os.path.join(OUT, 'fig_lit_year.png'); fig.savefig(p, dpi=200); plt.close(fig); return p


def exp_fig():
    names = ['S6 ref', 'E1 SE+EN', 'E2 HF merge', 'E3 handcrafted', 'E4 distill (test)', 'E5 multi-res', 'E6 2-way ens.', 'E8 3-way+XGB', 'E9 PCEN', 'E10 SpecAug', 'E11 192 frames']
    val = [62.26, 58.67, 52.90, 57.28, 48.57, 60.30, 63.83, 63.31, 58.57, 61.03, 63.26]
    colr = ['#7F7F7F'] + ['#C00000' if v < 62.26 else '#548235' for v in val[1:]]
    colr[-1] = '#2E75B6'
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.bar(range(len(val)), val, color=colr)
    for i, v in enumerate(val):
        ax.text(i, v + 0.5, f'{v:.1f}', ha='center', fontsize=7)
    ax.axhline(62.26, color='#555', ls=':', lw=1)
    ax.set_xticks(range(len(val))); ax.set_xticklabels(names, rotation=35, ha='right', fontsize=7)
    ax.set_ylim(40, 70); ax.set_ylabel('macro score [%]', fontsize=8)
    _style(ax)
    fig.tight_layout()
    p = os.path.join(OUT, 'fig_exp.png'); fig.savefig(p, dpi=200); plt.close(fig); return p
