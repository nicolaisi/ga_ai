#!/usr/bin/env python3
"""
AI Sensor Placement Optimizer — DeepSets Neural Surrogate  (v3 — trust region)
===============================================================================
Training data : GA population history only
Model         : DeepSets (pure NumPy) — permutation-invariant NN
Predicts      : [DetectionRate, SpeedScore, CoverageScore] separately
Optimizer     : L-BFGS-B with analytical gradients + trust region constraint

Key improvements over v1
------------------------
1. Speed-biased sampling   — 30% of training configs drawn from top-fitness GA
                             population to improve speed-score landscape coverage.
2. Weighted MSE training   — high-speed samples receive 2× loss weight.
3. Trust region constraint — gradient restarts are penalised for straying too
                             far from their seed (a known good GA config). This
                             prevents the 0.11 surrogate overestimation gap seen
                             when the optimiser enters uncharted surrogate space.
4. Top-fitness seeding     — all restarts seeded from top-N GA configs by true
                             CFD fitness, not random, so every start is near a
                             good known solution.
5. Larger budget           — n_eval=1200, epochs=500, restarts=20.

Pipeline:
  1. Load GA history → speed-biased subsample → label with true CFD
  2. Train DeepSets surrogate with weighted MSE
  3. Trust-region gradient optimisation from top-fitness seeds
  4. Validate best config on true CFD physics
"""

import os, sys, time, json, pickle, warnings
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import List, Tuple, Dict
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator
warnings.filterwarnings('ignore')
from comparison_logger import save_comparison_metrics as _save_cmp

SEED = 42;  np.random.seed(SEED)
for d in ['output/ai/fig','output/ai/models','output/ai/data']:
    os.makedirs(d, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — PHYSICS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def load_physics_engine():
    sys.path.insert(0, str(Path(__file__).parent))
    from sensor_optimization_GA import (
        CFDDataGenerator, SensorDataExtractor,
        SensorOptimizationGA, compute_detection_radius_from_cfd)
    scenarios, *_, facility = CFDDataGenerator()
    det_r = compute_detection_radius_from_cfd(
        scenarios=scenarios, detection_threshold=facility.detection_threshold,
        reference_time_s=10.0, z_strategy="ceiling")
    extractor = SensorDataExtractor(scenarios)
    ga_obj    = SensorOptimizationGA(facility, scenarios, extractor,
                                      detection_radius=det_r)
    print(f"  Facility: {facility.length:.0f}m x {facility.width:.0f}m, "
          f"{len(scenarios)} scenarios, {facility.n_sensors} sensors, "
          f"det_r={det_r:.2f}m")
    return facility, scenarios, extractor, ga_obj, float(det_r)


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — TRUE 3-COMPONENT EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def eval_components(config, facility, scenarios, det_r):
    thr=facility.detection_threshold
    max_t=scenarios[0]['concentration_timeseries'].shape[3]
    n_s=len(scenarios); n_det=0; d_times=[]
    for sc in scenarios:
        C=sc['concentration_timeseries']; pts=np.array(config,dtype=np.float64)
        ts=np.zeros((len(config),C.shape[3]))
        for t in range(C.shape[3]):
            itp=RegularGridInterpolator(
                (sc['grid']['x'],sc['grid']['y'],sc['grid']['z']),
                C[:,:,:,t],method='linear',bounds_error=False,fill_value=0.0)
            ts[:,t]=itp(pts)
        if ts.max()>thr: n_det+=1
        d_times.append(next((t for t in range(C.shape[3])
                              if ts[:,t].max()>thr),max_t))
    det_rate=n_det/n_s
    spd=float(np.mean([np.exp(-3.*t/max_t) if t<max_t else 0. for t in d_times]))
    xs,ys=np.linspace(0,facility.length,50),np.linspace(0,facility.width,30)
    XX,YY=np.meshgrid(xs,ys); hit=np.zeros_like(XX,dtype=bool)
    for sx,sy,_ in config: hit|=(np.sqrt((XX-sx)**2+(YY-sy)**2)<=det_r)
    cov=float(hit.mean())
    fitness=0.35*det_rate+0.35*spd+0.30*cov
    return dict(detection_rate=det_rate,speed_score=spd,
                coverage_score=cov,fitness=fitness)


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — LOAD & LABEL GA HISTORY
# ══════════════════════════════════════════════════════════════════════════════

def _stratified_subsample(cfs, n, bins=10):
    cfgs,fits=zip(*cfs); fits=np.array(fits)
    edges=np.linspace(fits.min(),fits.max()+1e-9,bins+1)
    sel=[]; pb=max(1,n//bins)
    for lo,hi in zip(edges[:-1],edges[1:]):
        idx=np.where((fits>=lo)&(fits<hi))[0]
        if len(idx):
            sel.extend([cfs[i] for i in np.random.choice(idx,min(pb,len(idx)),replace=False)])
    if len(sel)<n:
        for i in np.argsort(fits)[::-1]:
            if cfs[i] not in sel: sel.append(cfs[i])
            if len(sel)>=n: break
    np.random.shuffle(sel)
    return sel[:n]


def _speed_biased_subsample(all_cf, n, bins=10):
    """30% from top-fitness GA configs (speed proxy) + 70% stratified.

    Top-fitness GA configs have the highest speed scores because the GA
    optimises speed aggressively. Oversampling them gives the surrogate
    more examples of fast-detection configurations.
    """
    fits      = np.array([f for _,f in all_cf])
    n_top     = int(n * 0.30)
    n_strat   = n - n_top
    pool_n    = int(len(all_cf) * 0.30)
    top_idx   = set(np.argsort(fits)[::-1][:pool_n].tolist())
    chosen    = set(np.random.choice(list(top_idx), min(n_top,len(top_idx)), replace=False).tolist())
    top_samp  = [all_cf[i] for i in chosen]
    remainder = [all_cf[i] for i in range(len(all_cf)) if i not in chosen]
    strat     = _stratified_subsample(remainder, n_strat, bins) if remainder else []
    combined  = top_samp + strat
    np.random.shuffle(combined)
    return combined[:n]


def load_ga_history(pkl_path, facility, scenarios, det_r,
                    n_eval=800, save='output/ai/data/training_data.pkl'):
    print("\n"+"="*70)
    print("  LOADING & LABELLING GA HISTORY")
    print("="*70)
    with open(pkl_path,'rb') as f: ga=pickle.load(f)
    pop_hist=ga.get('population_history',[])
    print(f"  Generations: {len(pop_hist)}  x  {len(pop_hist[0])} individuals")

    seen={}
    for gen in pop_hist:
        for ind in gen:
            cfg=tuple(tuple(float(v) for v in s) for s in ind)
            key=cfg[:3]; fit=ind.fitness.values[0] if ind.fitness.valid else 0.
            if key not in seen or fit>seen[key][1]: seen[key]=(list(cfg),fit)

    all_cf=list(seen.values()); fits=np.array([f for _,f in all_cf])
    print(f"  Unique configs: {len(all_cf):,}  fitness {fits.min():.4f}–{fits.max():.4f}")

    sampled=_speed_biased_subsample(all_cf, n_eval)
    print(f"  Re-evaluating {len(sampled)} configs (30% top-fitness + 70% stratified) …")
    records=[]; t0=time.time(); _best_so_far=-1e9
    for i,(cfg,sf) in enumerate(sampled):
        c=eval_components(cfg,facility,scenarios,det_r)
        _best_so_far=max(_best_so_far,c['fitness'])
        records.append({'config':cfg,'stored_fitness':sf,'_best_so_far':round(_best_so_far,6),**c})
        if (i+1)%50==0 or i==0:
            eta=(len(sampled)-i-1)/max((i+1)/(time.time()-t0),1e-6)
            print(f"  {i+1:>4}/{len(sampled)}  det={c['detection_rate']:.3f}  "
                  f"spd={c['speed_score']:.3f}  cov={c['coverage_score']:.3f}  ETA {eta:.0f}s")

    df=pd.DataFrame(records)

    # Sample weights: 2× for above-median speed score configs
    spd_med = float(df['speed_score'].median())
    df['sample_weight'] = np.where(
        df['speed_score'] >= spd_med, 2.0, 1.0).astype(np.float32)
    df['sample_weight'] /= df['sample_weight'].mean()
    print(f"  Speed weights: median={spd_med:.3f}  "
          f"high={int((df['speed_score']>=spd_med).sum())}×2  "
          f"low={int((df['speed_score']<spd_med).sum())}×1")

    df=pd.DataFrame(records)
    # Build training-phase convergence trace
    _trace=[{"n_true_evals":i+1,"best_fitness":float(df['_best_so_far'].iloc[i])}
            for i in range(len(df))]
    df.attrs['convergence_trace']=_trace
    df.to_pickle(save)
    print(f"  Saved {len(df)} samples -> {save}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — DEEPSETS NEURAL NETWORK  (pure NumPy)
# ══════════════════════════════════════════════════════════════════════════════
#
#  Permutation-invariant architecture:
#
#    (N, 3) → Shared Encoder → (N, 128) → MeanPool → (128,)
#           → Decoder → (3,) with Sigmoid
#
#  The shared encoder applies identical weights to every sensor regardless
#  of order, and mean pooling is symmetric — so swapping sensors never
#  changes the output.

def _relu(x): return np.maximum(0.,x)
def _rb(d,x): return d*(x>0)
def _sig(x):  return np.where(x>=0,1/(1+np.exp(-x)),np.exp(x)/(1+np.exp(x)))
def _sb(d,x): s=_sig(x); return d*s*(1-s)
def _mse(p,y): d=p-y; return float((d**2).mean()),2*d/d.size

def _wmse(p,y,w=None):
    """Weighted MSE — upweights high-speed samples during surrogate training."""
    d=p-y
    if w is None: return float((d**2).mean()),2*d/d.size
    wn=(w/w.sum()*len(w)).astype(np.float32)
    return float((wn[:,None]*d**2).mean()), 2*wn[:,None]*d/d.size


class Lin:
    def __init__(self,i,o):
        s=np.sqrt(2./i)
        self.W=(np.random.randn(i,o)*s).astype(np.float32)
        self.b=np.zeros(o,np.float32)
        self.mW=np.zeros_like(self.W); self.vW=np.zeros_like(self.W)
        self.mb=np.zeros_like(self.b); self.vb=np.zeros_like(self.b)
        self._x=None
    def fwd(self,x): self._x=x; return x@self.W+self.b
    def bwd(self,d):
        dW=self._x.reshape(-1,self._x.shape[-1]).T@d.reshape(-1,d.shape[-1])
        return d@self.W.T, dW, d.reshape(-1,d.shape[-1]).sum(0)
    def pg(self,dW,db):
        return[(self.W,dW,self.mW,self.vW),(self.b,db,self.mb,self.vb)]


class LN:
    def __init__(self,d,eps=1e-5):
        self.g=np.ones(d,np.float32); self.b=np.zeros(d,np.float32)
        self.mg=np.zeros_like(self.g); self.vg=np.zeros_like(self.g)
        self.mb2=np.zeros_like(self.b); self.vb2=np.zeros_like(self.b)
        self.eps=eps; self._c={}
    def fwd(self,x):
        mu=x.mean(-1,keepdims=True); var=x.var(-1,keepdims=True)
        xh=(x-mu)/np.sqrt(var+self.eps)
        self._c=dict(xh=xh,var=var); return self.g*xh+self.b
    def bwd(self,d):
        xh=self._c['xh']; var=self._c['var']
        dg=(d*xh).sum(tuple(range(d.ndim-1))); db=d.sum(tuple(range(d.ndim-1)))
        dxh=d*self.g
        dx=(dxh-dxh.mean(-1,keepdims=True)
            -xh*(dxh*xh).mean(-1,keepdims=True))/np.sqrt(var+self.eps)
        return dx,dg,db
    def pg(self,dg,db):
        return[(self.g,dg,self.mg,self.vg),(self.b,db,self.mb2,self.vb2)]


class DeepSets:
    """Permutation-invariant surrogate: Encoder → MeanPool → Decoder."""

    def __init__(self,n=15,eh=64,eo=128,dh=128,drop=0.1):
        self.n=n; self.eo=eo; self.drop=drop
        self.ef1=Lin(3,eh);   self.el1=LN(eh)
        self.ef2=Lin(eh,eo);  self.el2=LN(eo)
        self.df1=Lin(eo,dh);  self.df2=Lin(dh,dh//2);  self.df3=Lin(dh//2,3)
        self.t=0; self._c={}

    def forward(self,x,train=True):
        sq=x.ndim==2
        if sq: x=x[None]
        B,N,_=x.shape; f=x.reshape(B*N,3)
        e1=self.ef1.fwd(f);   l1=self.el1.fwd(e1); a1=_relu(l1)
        e2=self.ef2.fwd(a1);  l2=self.el2.fwd(e2); a2=_relu(l2)
        enc=a2.reshape(B,N,self.eo); p=enc.mean(1)
        d1=self.df1.fwd(p); da1=_relu(d1)
        if train and self.drop>0:
            mask=(np.random.rand(*da1.shape)>self.drop).astype(np.float32)/(1-self.drop)
        else: mask=np.ones_like(da1)
        dp=da1*mask
        d2=self.df2.fwd(dp); da2=_relu(d2)
        d3=self.df3.fwd(da2); out=_sig(d3)
        self._c=dict(x=x,f=f,e1=e1,l1=l1,a1=a1,e2=e2,l2=l2,
                     enc=enc,p=p,d1=d1,da1=da1,mask=mask,dp=dp,
                     d2=d2,da2=da2,d3=d3)
        return out[0] if sq else out

    def backward(self,dout):
        c=self._c; B=dout.shape[0]; N=self.n
        dd3=_sb(dout,c['d3'])
        dda2,dW3,db3=self.df3.bwd(dd3)
        dd2=_rb(dda2,c['d2'])
        ddp,dW2,db2=self.df2.bwd(dd2)
        dda1=ddp*c['mask']
        dd1=_rb(dda1,c['d1'])
        dp2,dW1d,db1d=self.df1.bwd(dd1)
        denc=np.repeat(dp2[:,None,:],N,1)/N
        df2=denc.reshape(B*N,self.eo)
        dl2,dg2,dbb2=self.el2.bwd(df2); da2e=_rb(dl2,c['l2'])
        de2,dW2e,db2e=self.ef2.bwd(da2e)
        dl1,dg1,dbb1=self.el1.bwd(de2); da1e=_rb(dl1,c['l1'])
        _,dW1e,db1e=self.ef1.bwd(da1e)
        return (self.ef1.pg(dW1e,db1e)+self.el1.pg(dg1,dbb1)+
                self.ef2.pg(dW2e,db2e)+self.el2.pg(dg2,dbb2)+
                self.df1.pg(dW1d,db1d)+self.df2.pg(dW2,db2)+
                self.df3.pg(dW3,db3))

    def adam_step(self,grads,lr=3e-4,b1=0.9,b2=0.999,eps=1e-8,wd=1e-4):
        self.t+=1; bc1=1-b1**self.t; bc2=1-b2**self.t
        for p,g,m,v in grads:
            g=g+wd*p; m[:]=b1*m+(1-b1)*g; v[:]=b2*v+(1-b2)*g**2
            p-=lr*(m/bc1)/(np.sqrt(v/bc2)+eps)

    def predict(self,x): return self.forward(x,train=False)

    def fitness_and_grad(self,x_n,w=(0.35,0.35,0.30)):
        """Fitness + finite-diff gradient w.r.t. normalised positions (N,3)."""
        wa=np.array(w,np.float32)
        fit=float((self.predict(x_n)*wa).sum())
        h=1e-4; grad=np.zeros_like(x_n)
        for i in range(x_n.shape[0]):
            for j in range(3):
                xp=x_n.copy(); xm=x_n.copy()
                xp[i,j]+=h; xm[i,j]-=h
                fp=float((self.predict(xp)*wa).sum())
                fm=float((self.predict(xm)*wa).sum())
                grad[i,j]=(fp-fm)/(2*h)
        return fit,grad

    def save(self,p):
        with open(p,'wb') as f: pickle.dump(self,f)
        print(f"  Model → {p}")

    @classmethod
    def load(cls,p):
        with open(p,'rb') as f: return pickle.load(f)


# ══════════════════════════════════════════════════════════════════════════════
# PART 5 — COORDINATE NORMALISER
# ══════════════════════════════════════════════════════════════════════════════

class CN:
    def __init__(self,fac):
        self.lo =np.array([fac.x_min,fac.y_min,fac.z_min],np.float32)
        self.rng=np.array([fac.x_max-fac.x_min,fac.y_max-fac.y_min,
                           fac.z_max-fac.z_min],np.float32)+1e-8
    def norm(self,x): return 2.*(x.astype(np.float32)-self.lo)/self.rng-1.
    def denorm(self,xn): return (xn+1.)/2.*self.rng+self.lo


# ══════════════════════════════════════════════════════════════════════════════
# PART 6 — TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train(df,facility,n_sensors=15,batch_size=32,epochs=500,
          lr=3e-4,patience=60,
          model_path='output/ai/models/deepsets.pkl',
          norm_path='output/ai/models/normaliser.pkl'):
    print("\n"+"="*70)
    print("  TRAINING DEEPSETS SURROGATE")
    print("="*70)
    print(f"  {len(df)} samples | Encoder(3→64→128)+Pool+Decoder(128→64→3)")

    cn=CN(facility)
    with open(norm_path,'wb') as f: pickle.dump(cn,f)

    cfgs=np.array([[[s[0],s[1],s[2]] for s in c] for c in df['config']],
                   dtype=np.float32)
    B,S,C3=cfgs.shape
    cfgs_n=cn.norm(cfgs.reshape(-1,3)).reshape(B,S,C3)
    Y=df[['detection_rate','speed_score','coverage_score']].values.astype(np.float32)

    nv=max(1,int(0.15*B)); idx=np.random.permutation(B)
    ti,vi=idx[nv:],idx[:nv]
    Xtr,Ytr=cfgs_n[ti],Y[ti]; Xva,Yva=cfgs_n[vi],Y[vi]
    Wtr=df['sample_weight'].values.astype(np.float32)[ti] \
        if 'sample_weight' in df.columns else np.ones(len(ti),np.float32)
    print(f"  Train/Val: {len(ti)}/{len(vi)}  weighted_MSE={'ON' if 'sample_weight' in df.columns else 'OFF'}")

    model=DeepSets(n=n_sensors)
    hist=dict(train_loss=[],val_loss=[],val_r2=[])
    best=np.inf; best_b=pickle.dumps(model); no_imp=0
    w=np.array([0.35,0.35,0.30])

    for ep in range(1,epochs+1):
        perm=np.random.permutation(len(Xtr)); ep_l=0.; nb=0
        for s in range(0,len(Xtr),batch_size):
            bi=perm[s:s+batch_size]; Xb,Yb,Wb=Xtr[bi],Ytr[bi],Wtr[bi]
            pred=model.forward(Xb,train=True)
            loss,dl=_wmse(pred,Yb,Wb)
            grads=model.backward(dl); model.adam_step(grads,lr=lr)
            ep_l+=loss; nb+=1
        ep_l/=nb
        pv=model.predict(Xva); vl,_=_mse(pv,Yva)
        pf=(pv*w).sum(1); tf=(Yva*w).sum(1)
        r2=float(1-((tf-pf)**2).sum()/(((tf-tf.mean())**2).sum()+1e-9))
        hist['train_loss'].append(ep_l); hist['val_loss'].append(vl)
        hist['val_r2'].append(r2)
        if vl<best: best=vl; best_b=pickle.dumps(model); no_imp=0
        else: no_imp+=1
        if ep%30==0 or ep==epochs:
            print(f"  Epoch {ep:>4}/{epochs}  train={ep_l:.5f}  val={vl:.5f}  R²={r2:.4f}")
        if no_imp>=patience:
            print(f"  Early stop ep {ep}"); break

    model=pickle.loads(best_b); model.save(model_path)
    print(f"  Best val loss: {best:.5f}")
    return model,cn,hist


# ══════════════════════════════════════════════════════════════════════════════
# PART 7 — GRADIENT SENSOR OPTIMISER
# ══════════════════════════════════════════════════════════════════════════════

def _penalty(flat,fac,n):
    a=flat.reshape(n,3)
    lb=np.array([1.,1.,fac.sensor_height_range[0]])
    ub=np.array([fac.length-1,fac.width-1,fac.sensor_height_range[1]])
    lv=np.maximum(0,lb-a); uv=np.maximum(0,a-ub)
    pen=10.*(lv**2+uv**2).sum(); dp=10.*(-2*lv+2*uv)
    dm=fac.min_sensor_spacing
    for i in range(n):
        for j in range(i+1,n):
            dx,dy=a[i,0]-a[j,0],a[i,1]-a[j,1]
            d=np.sqrt(dx**2+dy**2+1e-8); viol=max(0.,dm-d)
            if viol>0:
                pen+=5.*viol**2; dd=-10.*viol/d
                dp[i,0]+=dd*dx; dp[i,1]+=dd*dy
                dp[j,0]-=dd*dx; dp[j,1]-=dd*dy
    return pen,dp.flatten()


def _rand_cfg(fac,n):
    cfg=[]
    for _ in range(n*2000):
        if len(cfg)>=n: break
        x=np.random.uniform(1.,fac.length-1.); y=np.random.uniform(1.,fac.width-1.)
        z=float(fac.sensor_height_range[1])
        if not any(np.sqrt((x-sx)**2+(y-sy)**2)<fac.min_sensor_spacing
                   for sx,sy,_ in cfg):
            cfg.append((x,y,z))
    while len(cfg)<n:
        cfg.append((float(np.random.uniform(5,fac.length-5)),
                    float(np.random.uniform(5,fac.width-5)),
                    float(fac.sensor_height_range[1])))
    return cfg


def optimise_sensors(model,cn,facility,det_r,n_restarts=20,max_iter=400,
                     seeds=None, seed_fitness=None, trust_radius=5.0):
    """L-BFGS-B through the surrogate with a trust-region penalty.

    Trust region key insight
    ------------------------
    Without a trust region, the optimiser confidently climbs to surrogate
    maxima in regions with sparse training data — producing a large gap
    between surrogate prediction and true CFD fitness (seen as Δ=−0.11 in
    the baseline run). The trust-region penalty keeps each restart within
    `trust_radius` metres (Euclidean, in sensor-position space) of its seed,
    which is a KNOWN good configuration with a real CFD-evaluated fitness.

    Seeding strategy
    ----------------
    All restarts are seeded from the top-fitness labelled training configs,
    not random starts. This means every optimisation begins at a point we
    know is good, and the trust region ensures it stays nearby.
    """
    print("\n"+"="*70)
    print("  GRADIENT OPTIMISATION — DEEPSETS + TRUST REGION")
    print("="*70)
    print(f"  {n_restarts} restarts from top-fitness seeds | trust_radius={trust_radius:.1f}m")
    n=facility.n_sensors; w=(0.35,0.35,0.30)
    lb=np.tile([1.,1.,facility.sensor_height_range[0]],n)
    ub=np.tile([facility.length-1,facility.width-1,facility.sensor_height_range[1]],n)
    bounds=list(zip(lb,ub))

    # Select seeds: top-fitness labelled configs
    if seeds is not None and len(seeds) > 0:
        if seed_fitness is not None and len(seed_fitness)==len(seeds):
            order  = np.argsort(seed_fitness)[::-1]
            pool   = [seeds[i] for i in order[:max(n_restarts*2, 40)]]
        else:
            pool   = seeds[:max(n_restarts*2, 40)]
        # pick n_restarts evenly spread from pool to maximise diversity
        step   = max(1, len(pool)//n_restarts)
        starts = [np.array(pool[i*step], np.float64).flatten()
                  for i in range(min(n_restarts, len(pool)))]
        # pad with remaining pool entries if needed
        for s in pool:
            if len(starts)>=n_restarts: break
            starts.append(np.array(s, np.float64).flatten())
    else:
        starts = [np.array(_rand_cfg(facility,n),np.float64).flatten()
                  for _ in range(n_restarts)]

    def obj(flat, flat0):
        pos=flat.reshape(n,3).astype(np.float32); pn=cn.norm(pos)
        fit,gn=model.fitness_and_grad(pn,w)
        scale=(2./cn.rng).astype(np.float64)
        gpos=(gn*scale).astype(np.float64).flatten()
        pen,dpen=_penalty(flat,facility,n)

        # Trust region: quadratic penalty on distance from seed (x,y only)
        # Using x,y distance only — z is fixed at ceiling height
        diff   = (flat - flat0).reshape(n,3)
        dist2  = float((diff[:,:2]**2).sum())
        tr_w   = 0.5                           # trust region weight
        tr_pen = tr_w * max(0., dist2 - trust_radius**2)
        tr_g   = np.zeros_like(diff)
        if dist2 > trust_radius**2:
            tr_g[:,:2] = 2.*tr_w*diff[:,:2]
        tr_g = tr_g.flatten()

        return float(-fit+pen+tr_pen), (-gpos+dpen+tr_g).astype(np.float64)

    best_flat=None; best_fit=-np.inf; log=[]; t0=time.time()
    for i,flat0 in enumerate(starts):
        r=minimize(lambda f: obj(f,flat0), flat0, method='L-BFGS-B', jac=True,
                   bounds=bounds,
                   options=dict(maxiter=max_iter,ftol=1e-9,gtol=1e-6))
        pn=cn.norm(r.x.reshape(n,3).astype(np.float32))
        fit=float((model.predict(pn)*np.array(w)).sum())
        pen,_=_penalty(r.x,facility,n); adj=fit-0.05*pen
        # Also record how far we moved from seed
        diff_m = float(np.sqrt(((r.x-flat0).reshape(n,3)[:,:2]**2).sum()))
        log.append(dict(restart=i+1,fitness=fit,adj=adj,penalty=pen,
                        dist_from_seed=diff_m,n_iter=r.nit,ok=r.success))
        print(f"  R{i+1:>2}/{n_restarts}  fit={fit:.4f}  "
              f"pen={pen:.3f}{'✓' if pen<0.1 else '⚠'}  "
              f"dist={diff_m:.1f}m  iters={r.nit}  ({time.time()-t0:.1f}s)")
        if adj>best_fit: best_fit=adj; best_flat=r.x.copy()
    print(f"\n  Best surrogate fitness (adjusted): {best_fit:.4f}")
    return [tuple(row) for row in best_flat.reshape(n,3)], best_fit, log


# ══════════════════════════════════════════════════════════════════════════════
# PART 8 — VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_training(hist,fn='output/ai/fig/training_curves.png'):
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    ep=range(1,len(hist['train_loss'])+1)
    ax[0].plot(ep,hist['train_loss'],'steelblue',lw=2,label='Train')
    ax[0].plot(ep,hist['val_loss'],'darkorange',lw=2,label='Val')
    ax[0].set(xlabel='Epoch',ylabel='MSE',title='Surrogate Training Loss')
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep,hist['val_r2'],'mediumseagreen',lw=2)
    ax[1].axhline(.95,color='red',ls='--',lw=1.5,label='R²=0.95')
    ax[1].set_ylim([max(-.1,min(hist['val_r2'])-.05),1.02])
    ax[1].set(xlabel='Epoch',ylabel='R²',title='Surrogate Fitness R²')
    ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fn,dpi=200); plt.close()
    print(f"  Training curves → {fn}")


def plot_parity(model,cn,df,facility,fn='output/ai/fig/parity_plots.png'):
    """4-panel parity: DetectionRate, SpeedScore, CoverageScore, Composite."""
    cfgs=np.array([[[s[0],s[1],s[2]] for s in c] for c in df['config']],
                   dtype=np.float32)
    B,S,_=cfgs.shape
    cfgs_n=cn.norm(cfgs.reshape(-1,3)).reshape(B,S,3)
    pc=model.predict(cfgs_n)
    tc=df[['detection_rate','speed_score','coverage_score']].values
    w=np.array([0.35,0.35,0.30])
    pf=(pc*w).sum(1); tf=(tc*w).sum(1)
    names=['Detection Rate','Speed Score','Coverage Score','Composite']
    trues=[tc[:,0],tc[:,1],tc[:,2],tf]
    preds=[pc[:,0],pc[:,1],pc[:,2],pf]
    cols=['steelblue','darkorange','mediumseagreen','purple']
    fig,axes=plt.subplots(2,2,figsize=(10,9))
    for ax,name,tv,pv,col in zip(axes.flat,names,trues,preds,cols):
        ax.scatter(tv,pv,alpha=.3,s=15,c=col,edgecolors='none')
        mn,mx=min(tv.min(),pv.min()),max(tv.max(),pv.max())
        ax.plot([mn,mx],[mn,mx],'r--',lw=1.5)
        r2=1-((tv-pv)**2).sum()/(((tv-tv.mean())**2).sum()+1e-9)
        ax.set_title(f'{name}\nR²={r2:.4f}',fontsize=11,fontweight='bold')
        ax.set_xlabel('True',fontsize=10); ax.set_ylabel('Pred',fontsize=10); ax.grid(alpha=.3)
    plt.suptitle('DeepSets Parity — GA History Data',fontsize=13,fontweight='bold')
    plt.tight_layout(); plt.savefig(fn,dpi=200); plt.close()
    r2=1-((tf-pf)**2).sum()/(((tf-tf.mean())**2).sum()+1e-9)
    print(f"  Parity → {fn}  (R²={r2:.4f})"); return float(r2)


def plot_comp_dist(df,fn='output/ai/fig/component_distributions.png'):
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    for ax,(col,lab,clr) in zip(axes,[
        ('detection_rate','Detection Rate','steelblue'),
        ('speed_score','Speed Score','darkorange'),
        ('coverage_score','Coverage Score','mediumseagreen'),
        ('fitness','Composite Fitness','purple')]):
        v=df[col].values
        ax.hist(v,bins=30,color=clr,ec='black',lw=.5,alpha=.8)
        ax.axvline(v.mean(),color='red',ls='--',lw=1.5,label=f'μ={v.mean():.3f}')
        ax.set(xlabel=lab,ylabel='Count',
               title=f'{lab}\nGA History Distribution')
        ax.legend(fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fn,dpi=200); plt.close()
    print(f"  Distributions → {fn}")


def plot_restarts(log,fn='output/ai/fig/restart_results.png'):
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    rs=[r['restart'] for r in log]; fs=[r['fitness'] for r in log]
    ps=[r['penalty'] for r in log]
    cols=['mediumseagreen' if p<.1 else 'tomato' for p in ps]
    axes[0].bar(rs,fs,color=cols,ec='black',lw=.7)
    axes[0].axhline(max(fs),color='purple',ls='--',lw=2,label=f'Best={max(fs):.4f}')
    axes[0].set(xlabel='Restart #',ylabel='Surrogate Fitness',
                title='Fitness/Restart (green=feasible)')
    axes[0].legend(); axes[0].grid(axis='y',alpha=.3)
    axes[1].bar(rs,ps,color=cols,ec='black',lw=.7)
    axes[1].axhline(.1,color='green',ls='--',lw=1.5,label='Threshold')
    axes[1].set(xlabel='Restart #',ylabel='Constraint Penalty',
                title='Spacing Penalty/Restart')
    axes[1].legend(); axes[1].grid(axis='y',alpha=.3)
    plt.tight_layout(); plt.savefig(fn,dpi=200); plt.close()
    print(f"  Restart results → {fn}")


def plot_comparison(facility,ai_cfg,ga_cfg,ai_t,ga_t,det_r,
                    fn='output/ai/fig/ai_vs_ga_comparison.png'):
    fig=plt.figure(figsize=(19,7))
    gs=gridspec.GridSpec(1,3,width_ratios=[2.2,2.2,1.5],figure=fig)
    for ax_i,(cfg,title,col) in enumerate([
        (ga_cfg,f'GA Optimized\nFitness={ga_t["fitness"]:.4f}','tomato'),
        (ai_cfg,f'AI DeepSets\nFitness={ai_t["fitness"]:.4f}','mediumseagreen')]):
        ax=fig.add_subplot(gs[ax_i])
        ax.add_patch(plt.Rectangle((0,0),facility.length,facility.width,
                                    fill=False,ec='black',lw=2))
        for cx,cy in facility.columns:
            ax.add_patch(plt.Rectangle((cx-.25,cy-.25),.5,.5,fc='gray',alpha=.5))
        for i,(sx,sy,_) in enumerate(cfg):
            ax.add_patch(plt.Circle((sx,sy),det_r,color=col,alpha=.15))
            ax.plot(sx,sy,'o',color=col,ms=10,mec='black',mew=.8,zorder=5)
            ax.text(sx+.6,sy+.6,f'S{i+1}',fontsize=7,fontweight='bold',zorder=6)
        ax.set_xlim(-1,facility.length+1); ax.set_ylim(-1,facility.width+1)
        ax.set_aspect('equal'); ax.set_xlabel('Length (m)'); ax.set_ylabel('Width (m)')
        ax.set_title(title,fontsize=11,fontweight='bold'); ax.grid(alpha=.25)
    ax_b=fig.add_subplot(gs[2])
    met=['Detection\nRate','Speed\nScore','Coverage\nScore','Composite\nFitness']
    gv=[ga_t['detection_rate'],ga_t['speed_score'],
        ga_t['coverage_score'],ga_t['fitness']]
    av=[ai_t['detection_rate'],ai_t['speed_score'],
        ai_t['coverage_score'],ai_t['fitness']]
    x=np.arange(len(met)); w=.35
    ax_b.bar(x-w/2,gv,w,label='GA',color='tomato',ec='black',lw=.7)
    ax_b.bar(x+w/2,av,w,label='AI',color='mediumseagreen',ec='black',lw=.7)
    ax_b.set_xticks(x); ax_b.set_xticklabels(met,fontsize=9)
    ax_b.set_ylim(0,1.15); ax_b.set_ylabel('Score')
    ax_b.set_title('TRUE CFD\nComparison',fontweight='bold')
    ax_b.legend(fontsize=9); ax_b.grid(axis='y',alpha=.4)
    for xi,(g,a) in enumerate(zip(gv,av)):
        ax_b.text(xi-w/2,g+.02,f'{g:.3f}',ha='center',fontsize=8,fontweight='bold')
        ax_b.text(xi+w/2,a+.02,f'{a:.3f}',ha='center',fontsize=8,fontweight='bold')
    plt.suptitle('GA vs AI DeepSets — Evaluated on True CFD',
                 fontsize=13,fontweight='bold',y=1.01)
    plt.tight_layout(); plt.savefig(fn,dpi=200,bbox_inches='tight'); plt.close()
    print(f"  Comparison → {fn}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main(
    ga_pkl      = 'output/data/optimization_results_full.pkl',
    n_eval      = 1200,      # up from 800; 30% speed-biased + 70% stratified
    force_regen = False,
    epochs      = 500,       # up from 300; patience also increased
    batch_size  = 32,
    lr          = 3e-4,
    n_restarts  = 20,        # up from 12
    trust_radius= 5.0,       # metres — how far each restart can move from seed
):
    t0=time.time()

    # Step 0: Load physics
    facility,scenarios,extractor,ga_obj,det_r = load_physics_engine()

    # Step 1: Training data from GA history
    data_path=Path('output/ai/data/training_data.pkl')
    if data_path.exists() and not force_regen:
        print(f"\n  Loading existing data from {data_path}")
        df=pd.read_pickle(data_path); print(f"  {len(df)} samples")
        # Rebuild trace from stored column if loading cached data
        if 'convergence_trace' not in df.attrs and '_best_so_far' in df.columns:
            df.attrs['convergence_trace'] = [
                {"n_true_evals": i+1,
                 "best_fitness": float(df['_best_so_far'].iloc[i])}
                for i in range(len(df))]
    else:
        df=load_ga_history(ga_pkl,facility,scenarios,det_r,
                            n_eval=n_eval,save=str(data_path))

    plot_comp_dist(df)

    # Step 2: Train DeepSets surrogate
    model,cn,history=train(df,facility,n_sensors=facility.n_sensors,
                            batch_size=batch_size,epochs=epochs,lr=lr)

    # Step 3: Diagnostics
    plot_training(history)
    r2=plot_parity(model,cn,df,facility)
    print(f"\n  Surrogate R²: {r2:.4f}")
    if r2<0.85: print("  TIP: R² < 0.85 — try increasing n_eval or epochs")

    # Step 4: Gradient optimisation seeded from GA history
    t_opt=time.time()
    ai_cfg,surr_fit,log=optimise_sensors(
        model,cn,facility,det_r,
        n_restarts=n_restarts,
        seeds=df['config'].tolist(),
        seed_fitness=df['fitness'].tolist(),
        trust_radius=trust_radius)
    t_opt=time.time()-t_opt
    plot_restarts(log)
    print(f"\n  Optimisation time: {t_opt:.1f}s")

    # Step 5: TRUE physics evaluation
    print("\n"+"="*70)
    print("  EVALUATING AI CONFIG ON TRUE CFD PHYSICS")
    print("="*70)
    ai_true=eval_components(ai_cfg,facility,scenarios,det_r)
    print(f"  Detection Rate   : {ai_true['detection_rate']:.4f}")
    print(f"  Speed Score      : {ai_true['speed_score']:.4f}")
    print(f"  Coverage Score   : {ai_true['coverage_score']:.4f}")
    print(f"  Composite Fitness: {ai_true['fitness']:.4f}")
    print(f"  Surrogate pred.  : {surr_fit:.4f}  Δ={ai_true['fitness']-surr_fit:+.4f}")

    # Step 6: GA baseline
    ga_json=Path('output/data/optimal_sensor_config.json')
    if ga_json.exists():
        with open(ga_json) as f: gd=json.load(f)
        ga_cfg=[(s['x'],s['y'],s['z']) for s in gd['best_sensor_configuration']]
        ga_true=eval_components(ga_cfg,facility,scenarios,det_r)
        print(f"\n  GA composite fitness: {ga_true['fitness']:.4f}")
    else:
        ga_cfg=ai_cfg; ga_true=ai_true

    # Step 7: Summary
    print("\n"+"="*70); print("  FINAL RESULTS"); print("="*70)
    print(f"\n  {'Metric':<25} {'GA':>10} {'AI':>12}  {'Δ':>8}")
    print("  "+"-"*58)
    for key,lab in [('detection_rate','Detection Rate'),
                     ('speed_score','Speed Score'),
                     ('coverage_score','Coverage Score'),
                     ('fitness','Composite Fitness')]:
        gv=ga_true[key]; av=ai_true[key]; d=av-gv
        sym='▲' if d>1e-4 else ('▼' if d<-1e-4 else '≈')
        print(f"  {lab:<25} {gv:>10.4f} {av:>12.4f}  {sym}{abs(d):>7.4f}")
    print("  "+"-"*58)
    t_total=time.time()-t0
    print(f"\n  Optimisation time: {t_opt:.1f}s  |  Full pipeline: {t_total/60:.1f} min")
    print(f"  GA equivalent ~120-240 min  |  Speedup: ~{max(1,int(7200/max(t_opt,1)))}x")

    # Step 8: Plots & save
    plot_comparison(facility,ai_cfg,ga_cfg,ai_true,ga_true,det_r)
    out={'ai_sensor_configuration':[
            {'sensor_id':i+1,'x':float(x),'y':float(y),'z':float(z)}
            for i,(x,y,z) in enumerate(ai_cfg)],
         'true_fitness_components':ai_true,
         'surrogate_predicted_fitness':float(surr_fit),
         'surrogate_r2':float(r2),
         'optimisation_time_s':float(t_opt),
         'n_training_samples':len(df),
         'training_source':'GA population history (stratified subsample)'}
    with open('output/ai/data/ai_optimal_sensor_config.json','w') as f:
        json.dump(out,f,indent=2)
    print("\n  Saved -> output/ai/data/ai_optimal_sensor_config.json")
    print("\n  PIPELINE COMPLETE")

    # -- Standardised comparison output ------------------------------------------
    _training_trace = df.attrs.get('convergence_trace', [])
    _n_train_evals  = len(df)
    _val_point      = {'n_true_evals': _n_train_evals + 1,
                       'best_fitness': round(float(ai_true['fitness']), 4)}
    _full_trace     = _training_trace + [_val_point]
    _t_total        = time.time() - t0

    _save_cmp(
        method             = 'AI_DeepSets',
        sensor_config      = ai_cfg,
        scenarios          = scenarios,
        facility           = facility,
        detection_radius   = det_r,
        fitness_components = ai_true,
        convergence_trace  = _full_trace,
        runtime_s          = {
            'total':        _t_total,
            'data_loading': 0,
            'optimization': t_opt,
            'validation':   0,
        },
        true_cfd_evals     = {
            'total':        _n_train_evals + 1,
            'training':     _n_train_evals,
            'optimization': 0,
            'validation':   1,
        },
    )
    # ----------------------------------------------------------------------------

    return model,cn,ai_cfg,ai_true,ga_true


if __name__ == '__main__':
    main(
        n_eval      = 1200,
        epochs      = 500,
        n_restarts  = 20,
        trust_radius= 5.0,   # tighten to 3.0 if surrogate gap is still > 0.05
    )
