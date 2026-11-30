"""Ошибка эмулятора по областям сердца и связь с параметрами (раздел 4.3 ВКР).
Запуск: python analysis/error_by_region.py <каталог с test_predictions.npz>"""
import numpy as np, json, sys
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
D=str(Path(__file__).resolve().parents[2] / 'data') + '/'; RUN=sys.argv[1]
z=np.load(RUN+'/test_predictions.npz',allow_pickle=True)
names=['Перегородка','Свободная стенка ЛЖ','Свободная стенка ПЖ','Верхушечная треть','Средняя треть','Базальная треть','Субэндокардиальный слой','Средний слой','Субэпикардиальный слой','Все узлы']
acc={n:[[],[]] for n in names}; per=[]; share={}
for case in ['10','11']:
    g=np.load(D+f'geom/geom_{case}.npz'); f=np.load(D+f'fea/fea_{case}.npz')
    X=g['coords'].astype(float); n=len(X); F=g['faces']; ft=g['face_type']
    lv=g['is_lv_node'].astype(bool)
    rv_endo_nodes=np.unique(F[ft==2]); epi_nodes=np.unique(F[ft==0])
    d_rv=cKDTree(X[rv_endo_nodes]).query(X)[0]; d_epi=cKDTree(X[epi_nodes]).query(X)[0]
    sept=lv&(d_rv<d_epi)            # узлы ЛЖ, ближе к эндокарду ПЖ, чем к эпикарду
    share[case]=(float(sept.mean()),float((lv&~sept).mean()),float((~lv).mean()))
    z_=g['uvc_z']; rho=g['uvc_rho']
    masks=[sept, lv&~sept, ~lv, z_<1/3, (z_>=1/3)&(z_<=2/3), z_>2/3, rho<1/3, (rho>=1/3)&(rho<=2/3), rho>2/3, np.ones(n,bool)]
    idx=np.where(z['cases']==case)[0]
    for k,i in enumerate(idx):
        up=z['u_pred'][i]; ut=f['u'][k]; assert np.allclose(z['params'][i],f['params'][k])
        e=np.linalg.norm(up-ut,axis=1); m=np.linalg.norm(ut,axis=1)
        for nm,ms in zip(names,masks): acc[nm][0].append(e[ms]); acc[nm][1].append(m[ms])
        p=f['params'][k]
        per.append(dict(case=case,mu=float(p[0]),kf=float(p[1]),ks=float(p[2]),plv=float(p[3]),ratio=float(p[4]),kepi=float(p[5]),kbase=float(p[6]),
            dp=float(p[3]*(1-p[4])),umean=float(m.mean()),rel=float(np.linalg.norm(up-ut)/np.linalg.norm(ut)),eabs=float(e.mean())))
out=[]
for nm in names:
    e=np.concatenate(acc[nm][0]); m=np.concatenate(acc[nm][1])
    out.append(dict(name=nm,mean=float(e.mean()),med=float(np.median(e)),p95=float(np.percentile(e,95)),u=float(m.mean()),rel=float(np.sqrt((e**2).sum()/(m**2).sum())*100),nodes=len(e)/32))
    print(f"{nm:26s} ош.ср {e.mean():.3f} мед {np.median(e):.3f} p95 {np.percentile(e,95):.3f} |u| {m.mean():.2f} отн.L2 {out[-1]['rel']:5.1f}% узлов {len(e)/32:.0f}")
print('доли узлов (перег., ЛЖ своб., ПЖ):',share)
corr={}
for c in ['mu','kf','ks','plv','ratio','dp','kepi','kbase','umean']:
    a=spearmanr([r[c] for r in per],[r['rel'] for r in per]); b=spearmanr([r[c] for r in per],[r['eabs'] for r in per])
    corr[c]=(float(a[0]),float(a[1]),float(b[0]),float(b[1])); print(f'{c:6s} отн: rho={a[0]:+.2f} p={a[1]:.3f} | абс: rho={b[0]:+.2f} p={b[1]:.3f}')
json.dump(dict(regions=out,per=per,share=share,corr=corr),open(RUN+'/regions.json','w'),ensure_ascii=False)
