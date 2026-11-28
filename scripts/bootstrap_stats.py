# -*- coding: utf-8 -*-
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT=Path("D:/Yolo/Vision-AI"); B=10000; rng=np.random.default_rng(42)
D=pd.read_csv(ROOT/"results/per_image_dets.csv"); G=pd.read_csv(ROOT/"results/per_image_gt.csv")
P=[0,10,20,30,50]; SEEDS=[42,123,456]

def prep(track):
    imgs=sorted(G[G.track==track].image.unique()); ix={n:i for i,n in enumerate(imgs)}
    n=len(imgs); gt=np.zeros((n,3))
    for _,r in G[G.track==track].iterrows(): gt[ix[r.image],int(r.cls)]=r.n_gt
    S={}
    for p in P:
        for s in SEEDS:
            d=D[(D.p==p)&(D.seed==s)&(D.track==track)].sort_values("conf",ascending=False)
            if d.empty: continue
            S[(p,s)]=(d.cls.to_numpy(int), d.tp.to_numpy(float),
                      np.array([ix[v] for v in d.image]), gt)
    return imgs,gt,S

def map50(cls,tp,widx,gt,w):
    aps=[]
    for c in (0,2):
        tot=float((w*gt[:,c]).sum())
        if tot<=0: continue
        m=cls==c
        if not m.any(): aps.append(0.0); continue
        wt=w[widx[m]]; t=tp[m]*wt; f=(1-tp[m])*wt
        ct=np.cumsum(t); cf=np.cumsum(f)
        rec=ct/tot; pre=ct/np.maximum(ct+cf,1e-16)
        mr=np.concatenate(([0.],rec,[1.])); mp=np.concatenate(([1.],pre,[0.]))
        mp=np.maximum.accumulate(mp[::-1])[::-1]
        aps.append(float(mp[np.searchsorted(mr,np.linspace(0,1,101),side="left")].mean()))
    return float(np.mean(aps)) if aps else np.nan

def recall(cls,tp,widx,gt,w,c=0):
    tot=float((w*gt[:,c]).sum()); m=cls==c
    return float((tp[m]*w[widx[m]]).sum()/tot) if tot>0 else np.nan

def boot(track, metric):
    imgs,gt,S=prep(track); n=len(imgs)
    W=rng.integers(0,n,size=(B,n))
    out=np.full((B,len(P)),np.nan)
    for j,p in enumerate(P):
        acc=np.zeros(B)
        for s in SEEDS:
            if (p,s) not in S: continue
            cls,tp,widx,g=S[(p,s)]
            for b in range(B):
                w=np.bincount(W[b],minlength=n).astype(float)
                acc[b]+= map50(cls,tp,widx,g,w) if metric=="map" else recall(cls,tp,widx,g,w)
        out[:,j]=acc/len(SEEDS)
    return out

mc=boot("clean_test","map"); mr=boot("fog_L5","rec")
dmc=(mc-mc[:,[0]])*100; dmr=(mr-mr[:,[0]])*100
rows=[]
for j,p in enumerate(P):
    lo_c,hi_c=np.percentile(dmc[:,j],[2.5,97.5]); lo_r,hi_r=np.percentile(dmr[:,j],[2.5,97.5])
    rows.append({"p":p,"dM_clean_pp":round(dmc[:,j].mean(),2),
                 "clean_CI_lo":round(lo_c,2),"clean_CI_hi":round(hi_c,2),
                 "dM_rob_pp":round(dmr[:,j].mean(),2),
                 "rob_CI_lo":round(lo_r,2),"rob_CI_hi":round(hi_r,2),
                 "admissible_CI":bool(lo_c>=-5.0),
                 "hypo15_confirmed":bool(lo_r>=15.0)})
T=pd.DataFrame(rows); T.to_csv(ROOT/"results/bootstrap_ci.csv",index=False)
print(T.to_string(index=False))

# sign-flip по парным разностям TP (пешеход, fog L5), усреднение по сидам
imgs,gt,S=prep("fog_L5"); n=len(imgs); gtp=gt[:,0]
def per_img_tp(p):
    acc=np.zeros(n)
    for s in SEEDS:
        cls,tp,widx,_=S[(p,s)]; m=cls==0
        acc+=np.bincount(widx[m],weights=tp[m],minlength=n)
    return acc/len(SEEDS)
pstar=int(T[T.admissible_CI].sort_values("dM_rob_pp",ascending=False).iloc[0]["p"])
d=per_img_tp(pstar)-per_img_tp(0); tot=gtp.sum()
def sf(e):
    obs=e.sum(); sg=rng.choice([-1.,1.],size=(B,n))
    return float(((sg*e).sum(1)>=obs).mean())
p_sup=sf(d); p_15=sf(d-0.15*gtp)
ps=sorted([p_sup,p_15]); holm=[min(1,ps[0]*2),min(1,ps[1])]
print(f"\np*={pstar}; sign-flip p(Δ>0)={p_sup:.4f}; p(Δ>=15pp)={p_15:.4f}; Holm={holm}")
(ROOT/"results/bootstrap_tests.txt").write_text(
    f"p*={pstar}\np_superiority={p_sup:.6f}\np_threshold15={p_15:.6f}\nHolm={holm}\nB={B}\n",encoding="utf-8")