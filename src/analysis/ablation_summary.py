import json,numpy as np,sys,os
from scipy.stats import wilcoxon
"""Сводка абляций: python analysis/ablation_summary.py <корень с run_*> base knn ..."""
R=sys.argv[1].rstrip('/')+'/'
runs=[r for r in sys.argv[2:] if os.path.exists(R+f'run_{r}/hss_metrics.json')]
P={};M={}
for k in runs:
    M[k]=json.load(open(R+f'run_{k}/hss_metrics.json')); P[k]=np.array([r['err_l2_rel'] for r in json.load(open(R+f'run_{k}/test_report.json'))['per_sample']])
for k in runs:
    m=M[k]['metrics']; t=m['test_full']
    print(f"{k:16s} val {m['val']['err_l2_rel']*100:5.2f} train {m['train']['err_l2_rel']*100:5.2f} sub {m['test_subgraph']['err_l2_rel']*100:5.2f} full {t['err_l2_rel']*100:5.2f} node {t['node_err_mm']:.3f} med {t['node_err_median_mm']:.3f} p95 {t['node_err_p95_mm']:.3f} R2 {t['r2']:.3f} Errm {t['err_mean']*100:.2f} t {M[k]['hss_inference_full_mesh_s']*1000:.0f}ms epoch_best? attn {np.round(M[k]['attention_by_stratum'],3)}")
b=P['base']
for k in runs:
    if k=='base': continue
    d=P[k]-b; print(f'{k}: хуже в {(d>0).sum()}/32, ср. изм {(P[k].mean()/b.mean()-1)*100:+.1f}%, p={wilcoxon(P[k],b).pvalue:.2g}')
