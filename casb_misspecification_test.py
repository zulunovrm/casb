"""Misspecified-noise experiments for the review rule (Section 3.4). Rule is fixed at delta=0.15, gamma=0.10."""
import numpy as np, warnings
from scipy.stats import norm
warnings.filterwarnings('ignore')
A=np.array([[1,2,3,1,2,2],[1/2,1,2,1/2,1,1],[1/3,1/2,1,1/3,1/2,1/2],[1,2,3,1,2,2],[1/2,1,2,1/2,1,1],[1/2,1,2,1/2,1,1]])
ev,evec=np.linalg.eig(A);k=np.argmax(ev.real);w=np.abs(evec[:,k].real);w/=w.sum()
lo,hi=.35,.65
cls=lambda R:np.where(R<lo,0,np.where(R<hi,1,2))
def gen(rng,N):
    comp=rng.choice(3,size=N,p=[.4,.25,.35]); mu=np.array([.1,.4,.7])[comp]; sd=np.array([.06,.1,.12])[comp]
    lev=np.clip(rng.normal(mu,sd),0,1); return np.clip(lev[:,None]+rng.normal(0,.06,(N,6)),0,1)
def review(Xo,delta,gamma=.10):
    R=Xo@w; s2=delta**2/3*(((w**2)*(Xo-R[:,None])**2).sum(1)+((w**2)*Xo**2).sum(1))
    m=np.minimum(abs(R-lo),abs(hi-R)); return norm.cdf(-m/np.sqrt(s2))>=gamma
S={'matched':lambda r,X:X*(1+r.uniform(-.15,.15,X.shape)),
   'gauss':lambda r,X:X*(1+r.normal(0,.15/np.sqrt(3),X.shape)),
   'corr':lambda r,X:X*(1+r.normal(0,.15/np.sqrt(3)*np.sqrt(.5),(len(X),1))+r.normal(0,.15/np.sqrt(3)*np.sqrt(.5),X.shape)),
   'under':lambda r,X:X*(1+r.uniform(-.30,.30,X.shape))}
for name,f in S.items():
    out=[]
    for seed in (1,2,3):
        r=np.random.default_rng(seed); X=gen(r,20000); ref=cls(X@w); Xo=f(r,X); h=cls(Xo@w); rv=review(Xo,.15); err=h!=ref
        out.append([(h==ref).mean(),rv.mean(),(h[~rv]==ref[~rv]).mean(),(rv&err).sum()/err.sum()])
    print(name,np.round(np.mean(out,0)*100,2))
