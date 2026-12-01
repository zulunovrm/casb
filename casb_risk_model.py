#!/usr/bin/env python3
"""
Supplementary code for: "A CASB-Based Risk-Scoring Model for Cloud Applications
with Uncertainty-Aware Access Decisions" (revision rev6).

Reproduces every number in Tables 2-5 and in the text of Sections 2.4-2.5, 3.1-3.4
(fixed seeds; NumPy + SciPy).  Table 1 (rubric) is the RUBRIC dictionary below.

    python casb_risk_model.py          # all results, written to results.json
    python casb_risk_model.py --test   # self-tests of Eq. (5) and of the stability region

Changes with respect to the previous version of this file
  * p_flip() now implements Eq. (5) of the paper: the convolution of the normal law of
    the perturbed score (std sigma_R, Eq. 4) with the uniform law of the threshold error
    (half-width delta_t), summed over ALL boundaries of the baseline class
    (one boundary for allow/block, both lo and hi for restrict).  The former
    Phi(-m/sqrt(sigma_R^2 + sigma_t^2)) approximation and the nearest-boundary rule are removed.
  * stability_region() returns the exact region of the thresholds (Section 2.4).
  * normality_diagnostics() supports the normal approximation of Section 2.5.
  * misspecification_experiment() implements the experiments of Section 3.4
    with Gaussian, correlated and under-estimated assessment errors.
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.special import ndtr                # standard normal distribution function

SEED = 20260401
LO, HI = 0.35, 0.65
RI6 = 1.24                                    # Saaty random index, n = 6
DW, DX, DT = 0.10, 0.15, 0.05                 # half-widths of the weight / attribute / threshold errors
GAMMA = 0.10                                  # tolerated flip probability of the review rule, Eq. (6)

# Internal order of the applications (the order of the random draws); Table 3 is printed sorted by risk.
APPS = ["Microsoft 365", "GitHub", "Salesforce", "Slack", "AWS (corporate)",
        "Dropbox (free tier)", "Shadow IT tool A", "Shadow IT tool B"]
X = np.array([
    [.05, .03, .08, .10, .05, .03], [.08, .10, .10, .20, .10, .08], [.07, .08, .07, .15, .08, .05],
    [.10, .15, .10, .20, .15, .10], [.10, .20, .05, .15, .05, .05], [.35, .45, .30, .30, .35, .55],
    [.75, .70, .60, .65, .70, .85], [.80, .65, .55, .70, .75, .90]])
t = 1 / 3                                     # exact reciprocal of 3 (Table 2 prints 1/3)
A = np.array([[1, 2, 3, 1, 2, 2], [.5, 1, 2, .5, 1, 1], [t, .5, 1, t, .5, .5],
              [1, 2, 3, 1, 2, 2], [.5, 1, 2, .5, 1, 1], [.5, 1, 2, .5, 1, 1]])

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


def score_terms(X, w, dw=DW, dx=DX):
    """Half-widths a_k of the 2n independent uniform terms U(-a_k, a_k) of the linearised score,
    R' - R = sum_i w_i u_i (x_i - R) + sum_i w_i x_i v_i  (Section 2.5)."""
    R = X @ w
    a_w = dw * w * np.abs(X - R[:, None])
    a_x = dx * w * X
    return np.concatenate([a_w, a_x], axis=1)


def sigma_R(X, w, dw=DW, dx=DX):              # Eq. (4)
    a = score_terms(X, w, dw, dx)
    return np.sqrt((a**2).sum(1) / 3)


def phi_pdf(z):
    return np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)


def G(z):                                     # G(z) = z*Phi(z) + phi(z)
    return z * ndtr(z) + phi_pdf(z)


def q_cross(d, sR, dt):
    """Probability that the perturbed score crosses a boundary at distance d>=0, Eq. (5):
    R' - R ~ N(0, sR^2) and boundary error eps ~ U(-dt, dt) independent.
    q = sR/(2 dt) * [G((dt-d)/sR) - G((-dt-d)/sR)];  q = Phi(-d/sR) if dt = 0."""
    d = np.asarray(d, float); sR = np.maximum(np.asarray(sR, float), 1e-12)
    if dt == 0:
        return ndtr(-d / sR)
    return sR / (2 * dt) * (G((dt - d) / sR) - G((-dt - d) / sR))


def boundary_distances(R, cls, lo=LO, hi=HI):
    """Distances from R to the boundaries in B_j: {lo} for allow, {lo, hi} for restrict, {hi} for block.
    Returns an array (m, 2); the entry is nan where the boundary does not belong to B_j."""
    R = np.asarray(R, float); cls = np.asarray(cls)
    d_lo = np.where(cls <= 1, np.abs(R - lo), np.nan)
    d_hi = np.where(cls >= 1, np.abs(R - hi), np.nan)
    return np.stack([d_lo, d_hi], axis=1)


def p_flip(R, sR, dt, lo=LO, hi=HI):
    """Eq. (5): p_j = sum_{b in B_j} q_j(|R_j - b|); returns (p, m) with m the distance to the nearest boundary of B_j."""
    cls = classify(R, lo, hi)
    D = boundary_distances(R, cls, lo, hi)
    q = np.where(np.isnan(D), 0.0, q_cross(np.nan_to_num(D, nan=0.0), sR[:, None], dt))
    return np.minimum(q.sum(1), 1.0), np.nanmin(D, axis=1)


def stability_region(R, cls):
    """Exact region of (lo, hi) that leaves the baseline partition `cls` of the scores R unchanged.
    By Eq. (2) (allow: R < lo; restrict: lo <= R < hi; block: R >= hi) the partition is kept iff
        max R[allow] < lo <= min R[restrict or block]   and   max R[allow or restrict] < hi <= min R[block],
    so the region is a rectangle: lo in (lo_min, lo_max], hi in (hi_min, hi_max]."""
    R = np.asarray(R); cls = np.asarray(cls)
    return dict(lo_min=float(R[cls == 0].max()), lo_max=float(R[cls >= 1].min()),
                hi_min=float(R[cls <= 1].max()), hi_max=float(R[cls == 2].min()))


def kendall(a, b):
    n = len(a); c = d = 0
    for i, j in combinations(range(n), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        c += s > 0; d += s < 0
    return (c - d) / (n * (n - 1) / 2)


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


# ---------------- normality of the perturbed score (Section 2.5) ----------------
C0_BE = 0.56                                  # Shevtsova (2010): absolute constant in the Lyapunov inequality


def normality_diagnostics(w, X, T=1_000_000, chunk=100_000, seed=SEED):
    """(a) analytic: Berry-Esseen bound and excess kurtosis of the linearised score (sum of independent uniforms);
    (b) Monte Carlo with T trials of the FULL perturbation (renormalised weights, clipping to [0,1]), scenario S2:
        Kolmogorov distance to N(R, sigma_R^2), skewness, excess kurtosis, and the probability of crossing the
        nearest boundary compared with Phi(-m/sigma_R) (fixed thresholds), and with Eq. (5) for dt = DT."""
    a = score_terms(X, w)
    var = (a**2).sum(1) / 3; s = np.sqrt(var)
    be = C0_BE * (a**3 / 4).sum(1) / s**3           # E|U(-a,a)|^3 = a^3/4
    kurt_lin = -(2 / 15) * (a**4).sum(1) / var**2   # fourth central moment of U(-a,a) is a^4/5
    n_eff = ((a**2).sum(1)) ** 2 / (a**4).sum(1)       # effective number of terms
    rng = np.random.default_rng(seed)
    R0 = X @ w; cls = classify(R0); m = len(R0)
    Rt = np.empty((T, m)); lo_t = np.empty(T); hi_t = np.empty(T)
    for k in range(0, T, chunk):
        wt, Xt, lo_c, hi_c = perturb(rng, w, X, DW, DX, DT, chunk)
        Rt[k:k + chunk] = np.einsum('tmn,tn->tm', Xt, wt); lo_t[k:k + chunk] = lo_c; hi_t[k:k + chunk] = hi_c
    ks, skew, kurt, tail_mc, tail_norm = [], [], [], [], []
    for j in range(m):
        z = np.sort(Rt[:, j]); F = (np.arange(1, T + 1)) / T
        cdf = ndtr((z - R0[j]) / s[j])
        ks.append(float(max((F - cdf).max(), (cdf - (F - 1 / T)).max())))
        c = z - z.mean(); sd = c.std()
        skew.append(float((c**3).mean() / sd**3)); kurt.append(float((c**4).mean() / sd**4 - 3))
    cls_t = np.where(Rt < LO, 0, np.where(Rt < HI, 1, 2))
    flip_mc = (cls_t != cls).mean(0)                                    # fixed thresholds (S2)
    cls_s3 = np.where(Rt < lo_t[:, None], 0, np.where(Rt < hi_t[:, None], 1, 2))
    flip_s3 = (cls_s3 != cls).mean(0)                                   # random thresholds (S3)
    p_norm, marg = p_flip(R0, s, 0.0); p_s3, _ = p_flip(R0, s, DT)
    return dict(sigma=s, be_bound=be, kurt_linear=kurt_lin, n_eff=n_eff, ks=np.array(ks), skew=np.array(skew),
                kurt_mc=np.array(kurt), flip_mc_fixed=flip_mc, flip_normal_fixed=p_norm, flip_mc_S3=flip_s3, flip_eq5_S3=p_s3, margin=marg,
                shift_mean=Rt.mean(0) - R0)


# ---------------- baselines ----------------
def topsis(X, w):
    V = X * w
    ip, im = V.min(0), V.max(0)               # ideal = lowest risk
    dp = np.sqrt(((V - ip)**2).sum(1)); dm = np.sqrt(((V - im)**2).sum(1))
    return dp / (dp + dm)                     # larger = riskier


METHODS = {
    "AHP-WSM (proposed)": lambda X, w: X @ w,
    "Equal-weight WSM": lambda X, w: X.mean(1),
    "TOPSIS (AHP weights)": topsis,
    "Max-attribute": lambda X, w: X.max(1),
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


# ---------------- synthetic stress test of the review rule (Sections 3.4) ----------------
def stress_test(w, N=20000, noise="uniform", delta_true=0.15, delta_assumed=0.15, gamma=GAMMA,
                seed=SEED, common_share=0.5, return_arrays=False):
    """Latent risk mixture -> true attributes x*; observed x = x*(1 + e), e = assessment error:
         noise = 'uniform'  e ~ U(-delta_true, delta_true)                       (the model assumed in Eq. 4)
         noise = 'gauss'    e ~ N(0, delta_true^2/3)                              (same variance, normal law)
         noise = 'corr'     e_i = sqrt(s) c + sqrt(1-s) g_i, c, g_i ~ N(0, delta_true^2/3) independent,
                            i.e. the share s of the error variance is common to all attributes of an application.
    The reference class is the model decision on x*.  The review rule uses sigma_R of Eq. (4) with delta_assumed and
    Eq. (5) with fixed thresholds (dt = 0)."""
    rng = np.random.default_rng(seed)
    comp = rng.choice(3, N, p=[.40, .25, .35])
    mean = np.array([.10, .40, .70])[comp]; sd = np.array([.06, .10, .12])[comp]
    z = np.clip(rng.normal(mean, sd), 0.01, 0.98)
    Xs = np.clip(z[:, None] + rng.normal(0, .06, (N, 6)), 0, 1)
    ctrue = classify(Xs @ w)
    s = delta_true / np.sqrt(3)
    if noise == "uniform":
        e = rng.uniform(-delta_true, delta_true, Xs.shape)
    elif noise == "gauss":
        e = rng.normal(0, s, Xs.shape)
    elif noise == "corr":
        e = np.sqrt(common_share) * rng.normal(0, s, (N, 1)) + np.sqrt(1 - common_share) * rng.normal(0, s, Xs.shape)
    else:
        raise ValueError(noise)
    Xo = np.clip(Xs * (1 + e), 0, 1)
    Ro = Xo @ w
    chard = classify(Ro)
    sR = np.sqrt(delta_assumed**2 / 3 * ((w**2) * Xo**2).sum(1))
    pf, _ = p_flip(Ro, sR, 0.0)
    review = pf >= gamma
    rnd = rng.random(N) < review.mean()       # random deferral with the same rate
    acc = lambda c, mk: float((c[mk] == ctrue[mk]).mean())
    wrong = chard != ctrue
    if return_arrays:
        return pf, wrong
    return dict(hard_acc=acc(chard, np.ones(N, bool)), review_rate=float(review.mean()),
                review_acc=acc(chard, ~review), random_acc=acc(chard, ~rnd),
                caught=float(review[wrong].mean()))


def misspecification_experiment(w, seeds=(1, 2, 3), N=20000):
    """Section 3.4: delta_assumed = 0.15 and gamma = 0.10 are kept while the true error is changed.
    Means over three independent runs (seeds 1-3)."""
    cases = {
        "matched (uniform, +-0.15)":                dict(noise="uniform", delta_true=0.15),
        "Gaussian, equal variance":                 dict(noise="gauss", delta_true=0.15),
        "correlated (half of variance common)":     dict(noise="corr", delta_true=0.15, common_share=0.5),
        "twice the assumed error (uniform, +-0.30)": dict(noise="uniform", delta_true=0.30),
    }
    out = {}
    for name, kw in cases.items():
        runs = [stress_test(w, N=N, seed=s, **kw) for s in seeds]
        out[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    return out


def calibration_table(w, noise="uniform", seeds=(1, 2, 3), N=20000,
                      bins=((0, .01), (.01, .05), (.05, .10), (.10, .25), (.25, .50), (.50, 1.01))):
    """Calibration of Eq. (5) in the synthetic population (delta_assumed = 0.15): predicted flip probability p_j
    versus the observed share of applications whose automatic decision differs from the reference class."""
    p, wrong = [], []
    for sd in seeds:
        a, b = stress_test(w, N=N, noise=noise, seed=sd, return_arrays=True); p.append(a); wrong.append(b)
    p = np.concatenate(p); wrong = np.concatenate(wrong); rows = []
    for lo, hi in bins:
        k = (p >= lo) & (p < hi)
        if k.sum():
            rows.append(dict(bin=[lo, min(hi, 1.0)], n=int(k.sum()), predicted=float(p[k].mean()), observed=float(wrong[k].mean())))
    return rows


# ---------------- self-tests ----------------
def self_test():
    rng = np.random.default_rng(1)
    # (i) Eq. (5) against direct simulation of  X - eps >= d,  X ~ N(0, s^2), eps ~ U(-dt, dt)
    for d, s, dt in [(0.024, 0.0142, 0.05), (0.0629, 0.0274, 0.05), (0.2, 0.03, 0.05), (0.01, 0.02, 0.0)]:
        n = 4_000_000
        sim = (rng.normal(0, s, n) - (rng.uniform(-dt, dt, n) if dt else 0) >= d).mean()
        print(f"d={d} s={s} dt={dt}:  Eq.(5) {float(q_cross(d, s, dt)):.5f}   simulation {sim:.5f}")
        assert abs(float(q_cross(d, s, dt)) - sim) < 4e-4
    # (ii) both boundaries of a restricted application are counted
    p, _ = p_flip(np.array([0.5]), np.array([0.12]), 0.0)
    ref = ndtr(-0.15 / 0.12) * 2
    print("restrict, two boundaries:", float(p[0]), "expected", float(ref)); assert abs(p[0] - ref) < 1e-12
    # (iii) stability region: the partition is unchanged exactly inside the region, closed/open ends included
    w = ahp_weights(A)[0]; R = X @ w; c0 = classify(R); reg = stability_region(R, c0)
    eps = 1e-9
    for lo, hi, ok in [(reg["lo_max"], reg["hi_max"], True), (reg["lo_min"] + eps, reg["hi_min"] + eps, True),
                       (reg["lo_min"], 0.5, False), (reg["lo_max"] + eps, 0.5, False),
                       (0.3, reg["hi_min"], False), (0.3, reg["hi_max"] + eps, False)]:
        assert bool((classify(R, lo, hi) == c0).all()) == ok, (lo, hi, ok)
    print("stability region verified:", reg)
    print("all self-tests passed")


# ---------------- main ----------------
def fmt_table(rows, head):
    widths = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: "  ".join(str(c).ljust(wd) for c, wd in zip(r, widths))
    return "\n".join([line(head)] + [line(r) for r in rows])


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test(); sys.exit()
    w, lam, ci, cr = ahp_weights(A)
    R = risk(X, w); cls = classify(R); order = np.argsort(R)
    sR = sigma_R(X, w)
    pf, marg = p_flip(R, sR, DT)                  # Eq. (5) with threshold noise
    pf_fixed, _ = p_flip(R, sR, 0.0)              # Eq. (5) with fixed thresholds
    res = dict(w=w.round(4).tolist(), lam=float(lam), ci=float(ci), cr=float(cr),
               R=R.round(5).tolist(), cls=cls.tolist(), sigR=sR.round(4).tolist(),
               pflip=pf.round(4).tolist(), pflip_fixed_thresholds=pf_fixed.round(4).tolist(), margin=marg.round(4).tolist())
    g = np.prod(A, 1)**(1 / 6); res["w_gm"] = (g / g.sum()).round(4).tolist()
    res["w_gm_max_diff"] = float(np.abs(g / g.sum() - w).max())

    s1 = mc(w, X, DW, 0, 0); s2 = mc(w, X, DW, DX, 0); s3 = mc(w, X, DW, DX, DT)
    sj = mc(w, X, 0, 0, 0, T=2000, A=A, sj=0.25)
    for k, s in dict(S1=s1, S2=s2, S3=s3, SJ=sj).items():
        res[k] = dict(Rmin=s["Rmin"].round(4).tolist(), Rmax=s["Rmax"].round(4).tolist(),
                      flip=(100 * s["flip"]).round(1).tolist(), exact=s["exact"], tau=s["tau"], cross=s["cross"])
    ms = method_stability(w)
    res["methods"] = {k: dict(score=v["score"].round(4).tolist(), exact=v["exact"], tau=v["tau"],
                              tau_vs_base=kendall(v["score"], R)) for k, v in ms.items()}
    res["w_sd_judgment"] = sj["wt"].std(0).round(4).tolist()
    res["w_sd_pm10"] = (w * DW / np.sqrt(3)).round(4).tolist()
    nz = cls != 0
    res["mae_eq5_vs_mc_S3_nonzero_apps"] = float(np.abs(pf - s3["flip"])[nz].mean() * 100)
    res["mae_eq5_vs_mc_S3_all_apps"] = float(np.abs(pf - s3["flip"]).mean() * 100)
    res["max_abs_err_eq5_vs_mc_S3"] = float(np.abs(pf - s3["flip"]).max() * 100)
    res["stability_region"] = stability_region(R, cls)
    rho = 0.70; res["cost"] = dict(rho=rho, c_r=LO * rho, c_b=HI * (1 - rho) + LO * rho)
    nd = normality_diagnostics(w, X)
    res["normality"] = {k: v.tolist() for k, v in nd.items()}
    res["stress_test"] = {str(d): stress_test(w, delta_true=d, delta_assumed=d) for d in (0.15, 0.30)}
    res["misspecification"] = misspecification_experiment(w)
    res["calibration_matched"] = calibration_table(w, "uniform")
    res["calibration_correlated"] = calibration_table(w, "corr")
    json.dump(res, open("results.json", "w"), indent=1, default=float)

    # ---- console report, numbered as in the paper ----
    print("Table 2: AHP weights", res["w"], f"lambda_max={lam:.4f} CI={ci:.4f} CR={cr:.4f}",
          "max |w_gm - w| =", round(res["w_gm_max_diff"], 4))
    print("\nTable 3: scores and decisions (ordered by increasing risk)")
    print(fmt_table([[APPS[i], *X[i], f"{R[i]:.4f}", ["allow", "restrict", "block"][cls[i]]] for i in order],
                    ["Application", "x1", "x2", "x3", "x4", "x5", "x6", "R", "D"]))
    reg = res["stability_region"]
    print("\nStability region: lo in (%.5f, %.5f],  hi in (%.5f, %.5f]" % (reg["lo_min"], reg["lo_max"], reg["hi_min"], reg["hi_max"]))
    print("\nTable 4: decision-flip rate, %  (MC scenarios S1-S3, 5000 trials, vs Eq. (5))")
    print(fmt_table([[APPS[i], f"{R[i]:.4f}", f"{marg[i]:.3f}", f"{100*s1['flip'][i]:.1f}", f"{100*s2['flip'][i]:.1f}",
                      f"{100*s3['flip'][i]:.1f}", f"{100*pf[i]:.1f}"] for i in order],
                    ["Application", "R", "m", "S1", "S2", "S3", "Eq.(5)"]))
    print("exact-order stability S1/S2/S3:", s1["exact"], s2["exact"], s3["exact"], " mean tau:", round(s2["tau"], 3),
          " cross-class order kept:", s2["cross"])
    print("MAE Eq.(5) vs MC (S3): non-zero apps %.2f, all apps %.2f, max %.2f points" % (
        res["mae_eq5_vs_mc_S3_nonzero_apps"], res["mae_eq5_vs_mc_S3_all_apps"], res["max_abs_err_eq5_vs_mc_S3"]))
    print("weights sd (judgment level, 2000 trials):", res["w_sd_judgment"], " flips:", res["SJ"]["flip"])
    print("\nTable 5: scoring methods under +-15% attribute noise")
    for k, v in res["methods"].items():
        print(f"{k:24s} tau_vs_base={v['tau_vs_base']:.2f} exact={100*v['exact']:.1f}% mean tau={v['tau']:.3f}")
    print("\nNormality of the perturbed score (scenario S2; 1e6 trials)")
    print(fmt_table([[APPS[i], f"{nd['sigma'][i]:.4f}", f"{nd['n_eff'][i]:.1f}", f"{nd['be_bound'][i]:.3f}", f"{nd['ks'][i]:.4f}",
                      f"{nd['skew'][i]:+.3f}", f"{nd['kurt_mc'][i]:+.3f}", f"{100*nd['flip_mc_fixed'][i]:.2f}",
                      f"{100*nd['flip_normal_fixed'][i]:.2f}"] for i in order],
                    ["Application", "sigma_R", "n_eff", "BE bound", "KS", "skew", "ex.kurt", "MC flip %", "Phi flip %"]))
    print("\nFlip probability of the nearest boundary, S3 (random thresholds), 1e6 trials: MC vs Eq. (5), %")
    for i in order[5:]:
        print(f"{APPS[i]:22s} MC {100*nd['flip_mc_S3'][i]:.2f}   Eq.(5) {100*nd['flip_eq5_S3'][i]:.2f}")
    print("\nStress test (matched noise):", json.dumps(res["stress_test"], indent=1))
    for key in ("calibration_matched", "calibration_correlated"):
        print("\nCalibration of Eq. (5):", key)
        for r in res[key]:
            print(f"  p in [{r['bin'][0]:.2f}, {r['bin'][1]:.2f})  n={r['n']:6d}  predicted {100*r['predicted']:.1f}%  observed {100*r['observed']:.1f}%")
    print("\nSection 3.4, misspecification (means of 3 runs):")
    for k, v in res["misspecification"].items():
        print(f"{k:44s} acc {100*v['hard_acc']:.1f} -> {100*v['review_acc']:.1f}  deferral {100*v['review_rate']:.1f}%  errors caught {100*v['caught']:.0f}%")
