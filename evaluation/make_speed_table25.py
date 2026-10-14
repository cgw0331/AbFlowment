#!/usr/bin/env python
"""Inference-cost table. It isolates the efficiency difference that comes from
replacing diffusion with flow matching.

The integrator is the fourth-order Runge-Kutta used in Section 3.2 and in the main
results. Euler would look better, since it costs one network evaluation per step,
but the rest of the paper was produced with RK4, so reporting the table on Euler
alone would mismatch the setting.

DiffAb is the only comparison because it shares the codebase, the encoder
(6 layers, res 128 / pair 64) and the conditioning; only the generative process
differs. MEAN and AbFlow have different architectures, so timing them would mix
the effect of the generative process with the effect of the architecture.

The quality axis is used here. This table compares the generator, and energies are
an outcome of the alignment stage, which is a different question. The metrics are
those of the left block of the main table.

Where the numbers come from
  time     from 'Start sampling' to 'Finished.' in each run's log.txt (model and data
           loading excluded). Run sequentially on an idle GPU, 15 screened contexts,
           10 designs per context, median.
  quality  struct_v2_sweep.csv (AAR/CAAR/RMSD) plus
           sweep_quality_20261008.json (Fnat/F1/ratio/sDiv)
  NFE      network function evaluations: 4 per rk4 step, 1 per denoising step.
"""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_CODE     model and training code root
#   ABFLOWMENT_DATA     processed SAbDab data and benchmark files
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_CODE = _os.environ.get('ABFLOWMENT_CODE', '/home/jovyan/AbFlowment/nca_fmAb_prior/diffab_cohesive_embed')
ABFLOWMENT_SAMPLES = _os.environ.get('ABFLOWMENT_SAMPLES', '/home/jovyan/AbFlowment/samples_v5')
ABFLOWMENT_WORK = _os.environ.get('ABFLOWMENT_WORK', '/home/jovyan/AbFlowment/acm_sac')
import csv, collections, glob, json, os, re, statistics as st
from datetime import datetime

S5 = ABFLOWMENT_SAMPLES
ROOT = f'{S5}/sweep25'
CLEAN = set(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
Q = json.load(open(f'{S5}/quality_sweep25.json'))
PARAM = {'DiffAb': (7.359, 3.310, 4.049), 'AbFlowment': (3.974, 0.0, 3.974)}

ROWS = [  # label, sampler, tag, steps, NFE per step.  None is a block separator.
    ('DiffAb',     'Denoising, 100 steps', 's25_diffab_s25_diffab',  100, 1),
    None,
    # Euler. 5 and 10 NFE capture where quality breaks down; 20, 40 and 100 NFE
    # pair exactly, on NFE, with the RK4 rows below.
    ('AbFlowment', 'Euler, 5 steps',       's25_e5_s25_e5',            5, 1),
    ('AbFlowment', 'Euler, 10 steps',      's25_e10_s25_e10',         10, 1),
    ('AbFlowment', 'Euler, 20 steps',      's25_e20_s25_e20',         20, 1),
    ('AbFlowment', 'Euler, 40 steps',      's25_e40_s25_e40',         40, 1),
    ('AbFlowment', 'Euler, 100 steps',     's25_e100_s25_e100',      100, 1),
    None,
    # RK4. At 4 NFE per step, 5, 10 and 25 steps pair with Euler 20, 40 and 100.
    ('AbFlowment', 'RK4, 5 steps',         's25_rk4_5_s25_rk4_5',      5, 4),
    ('AbFlowment', 'RK4, 10 steps',        's25_rk4_10_s25_rk4_10',   10, 4),
    ('AbFlowment', 'RK4, 25 steps',        's25_rk4_25_s25_rk4_25',   25, 4),
]
# The largest budget in this sweep. It is not the setting that produced the main
# results (RK4, 200 steps, 800 NFE); that setting is absent from this table.
# See sampling/README.md.
TOP = 's25_rk4_25_s25_rk4_25'
BASE = 's25_diffab_s25_diffab'            # reference for the speed multiples

# ---- time: the sampling span only, from each run's log.txt ----
_TS = re.compile(r'\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})::')


def _t(line):
    m = _TS.search(line)
    if not m:
        return None
    return (datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S').timestamp()
            + int(m.group(2)) / 1000)


def sampling_time(tag):
    """Median seconds to generate 10 designs, over the 15 screened contexts."""
    per = {}
    for d in sorted(glob.glob(f'{ROOT}/{tag}/*/')):
        ctx = '_'.join(os.path.basename(d.rstrip('/')).split('_')[1:5])
        if ctx not in CLEAN:
            continue
        lg = os.path.join(d, 'log.txt')
        if not os.path.exists(lg):
            continue
        a = b = None
        for ln in open(lg):
            if 'Start sampling' in ln:
                a = _t(ln)
            elif 'Finished.' in ln:
                b = _t(ln)
        if a and b:
            per[ctx] = b - a
    if not per:
        raise SystemExit(f'cannot read the timing: {tag}')
    return st.median(per.values()), len(per)


T = {}
for r in ROWS:
    if r is None:
        continue
    tag = r[2]
    T[tag] = sampling_time(tag)

# ---- quality ----
_s = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(f'{S5}/struct_v2_sweep25.csv')):
    if r['ctx'] not in CLEAN:
        continue
    for k in ('aar', 'caar', 'rmsd'):
        try:
            v = float(r[k])
            if v == v:
                _s[r['model']][k].append(v)
        except (ValueError, KeyError):
            pass


def M(tag, k):
    if k in ('aar', 'caar', 'rmsd'):
        v = _s[tag][k]
        return st.mean(v) if v else float('nan')
    return Q[tag][k]


def nfe(steps, per):
    return steps * per


def terminal():
    W = 122
    print('=' * W)
    print('inference cost and generation quality - 15 screened contexts, 10 designs per context, one GPU, run sequentially while idle')
    print('  Time covers the sampling loop only. NFE = network function evaluations (4 per RK4 step, 1 per denoising step).')
    print('=' * W)
    print(f"{'Model':<12}{'Sampler':<22}{'NFE':>5}{'Time/design':>13}{'vs Diff':>9}"
          f"{'AAR':>7}{'CAAR':>7}{'RMSD':>7}{'FnatFv':>8}{'FnatH3':>8}{'F1':>7}{'Ratio':>7}{'sDiv':>7}")
    print('-' * W)
    tb = T[BASE][0]
    shown = set()
    for r in ROWS:
        if r is None:
            print('-' * 20)
            continue
        lab, sam, tag, steps, per = r
        name = '' if lab in shown else lab
        shown.add(lab)
        t10 = T[tag][0]
        sp = '--' if tag == BASE else f'{tb / t10:.1f}x'
        mark = '  <- largest budget in this sweep (not the main-results setting)' if tag == TOP else ''
        print(f'{name:<12}{sam:<22}{nfe(steps, per):>5}{t10 / 10:>12.3f}s{sp:>9}'
              f"{M(tag,'aar'):>7.3f}{M(tag,'caar'):>7.3f}{M(tag,'rmsd'):>7.2f}"
              f"{M(tag,'fnat_fv'):>8.3f}{M(tag,'fnat_h3'):>8.3f}{M(tag,'f1_h3'):>7.3f}"
              f"{M(tag,'ratio'):>7.2f}{M(tag,'sdiv'):>7.2f}{mark}")
    print('-' * W)
    E = {20: 's25_e20_s25_e20', 40: 's25_e40_s25_e40',
         100: 's25_e100_s25_e100'}
    R = {20: 's25_rk4_5_s25_rk4_5', 40: 's25_rk4_10_s25_rk4_10',
         100: 's25_rk4_25_s25_rk4_25'}
    print('  The two integrators at matched NFE - Fnat_H3 and designs per second at equal compute')
    for n in (20, 40, 100):
        e, r = E[n], R[n]
        print(f"    {n:>4} NFE   Euler {M(e,'fnat_h3'):.3f} ({T[e][0]/10:.3f}s)"
              f"   RK4 {M(r,'fnat_h3'):.3f} ({T[r][0]/10:.3f}s)"
              f"   diff {M(r,'fnat_h3')-M(e,'fnat_h3'):+.3f}")
    lo5 = 's25_e5_s25_e5'
    print(f"  knee: 5 NFE {M(lo5,'fnat_h3'):.3f} -> 20 NFE {M(R[20],'fnat_h3'):.3f} "
          f"-> 100 NFE {M(TOP,'fnat_h3'):.3f}  (flat above 20 NFE)")
    print(f"  Diversity depends on the integrator: at 20 NFE, Euler sDiv {M(E[20],'sdiv'):.2f} against "
          f"RK4 {M(R[20],'sdiv'):.2f}")
    print(f"  Cost of saturating: the Fnat_H3 difference between 20 and 100 NFE is "
          f"{abs(M(TOP,'fnat_h3')-M(R[20],'fnat_h3')):.3f}, for {T[TOP][0]/T[R[20]][0]:.1f}x the time")
    print(f"  parameters: of DiffAb's {PARAM['DiffAb'][0]:.2f} M, {PARAM['DiffAb'][1]:.2f} M serve the rotation diffusion")
    print(f"    - an IGSO(3) angle table. Counting only the trained network, {PARAM['DiffAb'][2]:.2f} M against "
          f"{PARAM['AbFlowment'][2]:.2f} M, effectively the same.")
    print('=' * W)


def latex(path=ABFLOWMENT_WORK + '/paper_sac/table_speed25.tex'):
    tb = T[BASE][0]
    L = [r'\begin{table*}[t]', r'\centering', r'\footnotesize',
         r'\setlength{\tabcolsep}{3pt}',
         r'\caption{Sampling cost and generation quality on the 25 screened',
         r'contexts, ten designs per context. Time covers the sampling loop only. NFE',
         r'counts network evaluations: one per Euler step, four per Runge--Kutta step,',
         r'and one per denoising step. The Euler and Runge--Kutta rows at $20$, $40$ and',
         r'$100$ evaluations are matched in NFE and compare the two integrators at equal',
         r'cost. DiffAb appears once because its released sampler walks the schedule it',
         r'was trained with and exposes no step count. Quality columns are those of',
         r'Table~\ref{tab:main}.}',
         r'\label{tab:speed}',
         r'\begin{tabular}{llrrr|cccccccc}', r'\toprule',
         r'& & & & & \multicolumn{8}{c}{\emph{Generation quality}} \\',
         r'\cmidrule(lr){6-13}',
         (r'Model & Sampler & NFE & \multicolumn{1}{c}{\makecell{Time per\\design (s)}} & '
          r'\multicolumn{1}{c|}{\makecell{Speed vs.\\diffusion}} & AAR$\uparrow$ & '
          r'CAAR$\uparrow$ & RMSD$\downarrow$ & Fnat$_{\text{Fv}}\uparrow$ & '
          r'Fnat$_{\text{H3}}\uparrow$ & F1$_{\text{H3}}\uparrow$ & Ratio & sDiv \\'),
         r'\midrule']
    shown = set()
    for r in ROWS:
        if r is None:
            L.append(r'\midrule')
            continue
        lab, sam, tag, steps, per = r
        if lab in shown:
            name = ''
        else:
            name = r'\textbf{AbFlowment}' if lab == 'AbFlowment' else lab
            shown.add(lab)
        t10 = T[tag][0]
        sp = '--' if tag == BASE else f'${tb / t10:.1f}\\times$'
        L.append(f'{name} & {sam} & ${nfe(steps, per)}$ & ${t10/10:.3f}$ & {sp} & '
                 f"${M(tag,'aar'):.3f}$ & ${M(tag,'caar'):.3f}$ & ${M(tag,'rmsd'):.2f}$ & "
                 f"${M(tag,'fnat_fv'):.3f}$ & ${M(tag,'fnat_h3'):.3f}$ & ${M(tag,'f1_h3'):.3f}$ & "
                 f"${M(tag,'ratio'):.2f}$ & ${M(tag,'sdiv'):.2f}$ \\\\")
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    open(path, 'w').write('\n'.join(L))
    print(f'wrote {path}')


if __name__ == '__main__':
    terminal()
    latex()
