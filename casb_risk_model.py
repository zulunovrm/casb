#!/usr/bin/env python3
"""
Supplementary code for: "A CASB-Based Risk-Scoring Model for Cloud Applications
with Uncertainty-Aware Access Decisions".
Reproduces every number in Tables 2-6 (fixed seed, NumPy + SciPy only).
Run:  python casb_risk_model.py
"""
import json
import numpy as np
from math import erf, sqrt
from itertools import combinations

SEED = 20260401
LO, HI = 0.35, 0.65
RI6 = 1.24                                   # Saaty random index, n = 6
APPS = ["Microsoft 365", "GitHub", "Salesforce", "Slack", "AWS (corporate)",
        "Dropbox (free)", "Unsanctioned tool A", "Unverified SaaS B"]
X = np.array([
 [.05,.03,.08,.10,.05,.03], [.08,.10,.10,.20,.10,.08], [.07,.08,.07,.15,.08,.05],
 [.10,.15,.10,.20,.15,.10], [.10,.20,.05,.15,.05,.05], [.35,.45,.30,.30,.35,.55],
 [.75,.70,.60,.65,.70,.85], [.80,.65,.55,.70,.75,.90]])
t = 1/3                                      # exact reciprocal of 3 (Table 3 prints 0.33)
A = np.array([[1,2,3,1,2,2],[.5,1,2,.5,1,1],[t,.5,1,t,.5,.5],
              [1,2,3,1,2,2],[.5,1,2,.5,1,1],[.5,1,2,.5,1,1]])


# Full five-level rubric behind Table 1 (anchors 0, .25, .5, .75, 1)
RUBRIC = {
 "x1 data-at-rest weakness": ["customer-managed keys + SOC 2/ISO 27001", "provider-managed encryption, attested", "encryption present, unverified", "partial/optional encryption", "none/unknown"],
 "x2 IAM weakness": ["SSO (SAML/OIDC), mandatory MFA, granular RBAC", "SSO available, MFA optional", "local accounts with MFA", "local accounts, no MFA", "shared/anonymous accounts"],
 "x3 availability/DDoS": [">=99.9% SLA, multi-region, DDoS mitigation", ">=99.9% SLA single region", "99-99.9% SLA", "no formal SLA", "frequent outages / no DDoS protection"],
 "x4 known vulnerabilities": ["no CVEs in 24 months", "low severity, patched <30 days", "moderate severity", "high severity, slow patching", "actively exploited / unpatched critical CVE"],
 "x5 outdated technology": ["modern, >= monthly releases", "maintained, quarterly updates", "infrequent updates", "legacy stack, rare updates", "unmaintained / end-of-life"],
 "x6 compliance non-conformance": ["ISO 27001, SOC 2 Type II, GDPR/CCPA verified", "in progress / self-attested", "partial documentation", "none provided", "known violations / non-response"],
}

# ---------------- core model (Eqs. 1-6) ----------------
def ahp_weights(A):
    n = A.shape[0]
    vals, vecs = np.linalg.eig(A)
    i = np.argmax(vals.real)
    w = np.abs(vecs[:, i].real); w /= w.sum()
    lam = vals.real[i]
    ci = (lam - n) / (n - 1)
    return w, lam, ci, ci / RI6

def risk(X, w):                               # Eq. (1)
    return X @ w

def classify(r, lo=LO, hi=HI):                # Eq. (2): 0 allow, 1 restrict, 2 block
    return np.where(r < lo, 0, np.where(r < hi, 1, 2))

def sigma_R(X, w, dw=0.10, dx=0.15):          # Eq. (4): first-order std of the perturbed score
    R = X @ w
    var_w = dw**2/3 * ((w**2) * (X - R[:, None])**2).sum(1)
    var_x = dx**2/3 * ((w**2) * X**2).sum(1)
    return np.sqrt(var_w + var_x)

def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))

def p_flip(R, sR, st, lo=LO, hi=HI):          # Eq. (5): decision-flip probability
    s = np.sqrt(sR**2 + st**2)
    m = np.minimum(np.abs(R - lo), np.abs(R - hi))
    return np.array([phi(-mi/si) if si > 0 else 0.0 for mi, si in zip(m, s)]), m

def kendall(a, b):
    n = len(a); c = d = 0
    for i, j in combinations(range(n), 2):
        s = np.sign(a[i]-a[j]) * np.sign(b[i]-b[j])
        c += s > 0; d += s < 0
    return (c - d) / (n*(n-1)/2)

# ---------------- Monte Carlo ----------------
def perturb(rng, w, X, dw, dx, dt, T):
    m, n = X.shape
    wt = w * (1 + rng.uniform(-dw, dw, (T, n))) if dw else np.tile(w, (T, 1))
    wt /= wt.sum(1, keepdims=True)
    Xt = np.clip(X * (1 + rng.uniform(-dx, dx, (T, m, n))), 0, 1) if dx else np.tile(X, (T, 1, 1))
    lo = LO + rng.uniform(-dt, dt, T) if dt else np.full(T, LO)
    hi = HI + rng.uniform(-dt, dt, T) if dt else np.full(T, HI)
    return wt, Xt, lo, hi

def mc(w, X, dw, dx, dt, T=5000, seed=SEED, A=None, sj=None):
    rng = np.random.default_rng(seed)
    R0 = X @ w; c0 = classify(R0); rk0 = np.argsort(np.argsort(R0))
    wt, Xt, lo, hi = perturb(rng, w, X, dw, dx, dt, T)
    if sj:                                    # judgment-level perturbation of the AHP matrix
        wt = np.empty((T, 6))
        for k in range(T):
            B = A.copy(); iu = np.triu_indices(6, 1)
            B[iu] = A[iu] * np.exp(rng.normal(0, sj, len(iu[0])))
            B[(iu[1], iu[0])] = 1 / B[iu]
            wt[k] = ahp_weights(B)[0]
    Rt = np.einsum('tmn,tn->tm', Xt, wt)
    ct = np.where(Rt < lo[:, None], 0, np.where(Rt < hi[:, None], 1, 2))
    flip = (ct != c0).mean(0)
    rk = np.argsort(np.argsort(Rt, 1), 1)
    exact = (rk == rk0).all(1).mean()
    tau = np.mean([kendall(Rt[k], R0) for k in range(0, T, 5)])
    cross = np.ones(T, bool)                  # order between different baseline classes preserved?
    for i, j in combinations(range(len(R0)), 2):
        if c0[i] != c0[j]:
            lo_i, hi_j = (i, j) if R0[i] < R0[j] else (j, i)
            cross &= Rt[:, lo_i] < Rt[:, hi_j]
    return dict(Rmin=Rt.min(0), Rmax=Rt.max(0), flip=flip, exact=exact, tau=tau, cross=cross.mean(), wt=wt)

# ---------------- baselines ----------------
def topsis(X, w):
    V = X * w
    ip, im = V.min(0), V.max(0)               # ideal = lowest risk
    dp = np.sqrt(((V - ip)**2).sum(1)); dm = np.sqrt(((V - im)**2).sum(1))
    return dp / (dp + dm)                     # larger = riskier

METHODS = {
 "AHP-WSM (proposed)": lambda X, w: X @ w,
 "Equal-weight WSM":   lambda X, w: X.mean(1),
 "TOPSIS (AHP weights)": topsis,
 "Max-attribute":      lambda X, w: X.max(1),
}
def method_stability(w, T=5000, dx=0.15, seed=SEED):
    out = {}
    for name, f in METHODS.items():
        rng = np.random.default_rng(seed)
        r0 = f(X, w); rk0 = np.argsort(np.argsort(r0)); ex = 0; taus = []
        for k in range(T):
            Xt = np.clip(X * (1 + rng.uniform(-dx, dx, X.shape)), 0, 1)
            r = f(Xt, w); ex += (np.argsort(np.argsort(r)) == rk0).all()
            if k % 5 == 0: taus.append(kendall(r, r0))
        out[name] = dict(score=r0, exact=ex / T, tau=float(np.mean(taus)))
    return out

# ---------------- synthetic stress test ----------------
def synthetic(w, N=20000, delta=0.15, gamma=0.10, seed=SEED):
    """True attributes x*; observed x = x*(1+U(-delta,delta)) (assessment error).
    'True' class = model decision on x* (tests robustness to assessment noise only)."""
    rng = np.random.default_rng(seed)
    comp = rng.choice(3, N, p=[.40, .25, .35])
    mean = np.array([.10, .40, .70])[comp]; sd = np.array([.06, .10, .12])[comp]
    z = np.clip(rng.normal(mean, sd), 0.01, 0.98)
    Xs = np.clip(z[:, None] + rng.normal(0, .06, (N, 6)), 0, 1)
    ctrue = classify(Xs @ w)
    Xo = np.clip(Xs * (1 + rng.uniform(-delta, delta, Xs.shape)), 0, 1)
    Ro = Xo @ w
    chard = classify(Ro)
    sR = np.sqrt(delta**2/3 * ((w**2) * Xo**2).sum(1))
    pf, _ = p_flip(Ro, sR, np.zeros(N))
    review = pf >= gamma
    rnd = rng.random(N) < review.mean()       # random deferral with the same rate
    acc = lambda c, m: float((c[m] == ctrue[m]).mean())
    return dict(hard_acc=acc(chard, np.ones(N, bool)), review_rate=float(review.mean()),
                review_acc=acc(chard, ~review), random_acc=acc(chard, ~rnd),
                caught=float(review[chard != ctrue].mean()))

if __name__ == "__main__":
    w, lam, ci, cr = ahp_weights(A)
    R = risk(X, w); cls = classify(R)
    sR = sigma_R(X, w); st = 0.05/np.sqrt(3)
    pf, marg = p_flip(R, sR, np.full(8, st))
    res = dict(w=w.round(4).tolist(), lam=float(lam), ci=float(ci), cr=float(cr),
               R=R.round(4).tolist(), cls=cls.tolist(), sigR=sR.round(4).tolist(),
               pflip=pf.round(3).tolist(), margin=marg.round(4).tolist())
    # geometric-mean (row) weights as a cross-check of the eigenvector
    g = np.prod(A, 1)**(1/6); res["w_gm"] = (g/g.sum()).round(4).tolist()
    s1 = mc(w, X, .10, 0, 0); s2 = mc(w, X, .10, .15, 0); s3 = mc(w, X, .10, .15, .05)
    sj = mc(w, X, 0, 0, 0, T=2000, A=A, sj=0.25)
    for k, s in dict(S1=s1, S2=s2, S3=s3, SJ=sj).items():
        res[k] = dict(Rmin=s["Rmin"].round(4).tolist(), Rmax=s["Rmax"].round(4).tolist(),
                      flip=(100*s["flip"]).round(1).tolist(), exact=s["exact"], tau=s["tau"], cross=s["cross"])
    ms = method_stability(w)
    res["methods"] = {k: dict(score=v["score"].round(4).tolist(), exact=v["exact"], tau=v["tau"],
                              tau_vs_base=kendall(v["score"], R)) for k, v in ms.items()}
    res["w_sd_judgment"] = sj["wt"].std(0).round(4).tolist()
    res["w_sd_pm10"] = (w * 0.10 / np.sqrt(3)).round(4).tolist()
    res["mae_analytic_vs_mc"] = float(np.abs(pf - s3["flip"])[5:].mean() * 100)
    res["synthetic"] = {str(d): synthetic(w, delta=d) for d in (0.15, 0.30)}
    # threshold-stability region of the 8-app partition
    Rs = np.sort(R); res["region"] = dict(lo_range=[float(Rs[4]), float(Rs[5])], hi_range=[float(Rs[5]), float(Rs[6])])
    # cost-based reading of (lo, hi):  lo = c_r/rho, hi = (c_b - c_r)/(1 - rho)
    rho = 0.70; res["cost"] = dict(rho=rho, c_r=LO*rho, c_b=HI*(1-rho)+LO*rho)
    json.dump(res, open("results.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
