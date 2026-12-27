"""Figures 2 and 3 of the article (four panels, written as separate PDF files).

Usage: python make_figures.py [output_directory]     (default: ./figures next to this script)

fig2_left.pdf   principal and non-principal null rays of constant latitude, seen along the rotation axis
fig2_right.pdf  latitudes excluded from the test as a function of the rotation parameter
fig3_left.pdf   Gram curves (mu, nu sin^2 theta0) of the non-principal rays
fig3_right.pdf  real points of the curve y^2 = calR(x) and the arc described by an exterior ray
Units: M = 1.
"""
import logging
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "lines.linewidth": 1.5, "pdf.fonttype": 42, "axes.unicode_minus": False,
})
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
SIZE = (3.35, 2.95)
M = 1.0

def calR(r, a, th):
    alpha = a*a*np.cos(th)**2
    beta = 8*M*a*a*np.sin(th)**2
    return (r*r + alpha)**2 + beta*r

def theta_crit(a):
    """Latitude in (0, pi/2) at which calR has a double root: |a| = (3 sqrt 3/2) M sin^2/cos^3."""
    return brentq(lambda th: 1.5*np.sqrt(3)*M*np.sin(th)**2/np.cos(th)**3 - a, 1e-9, np.pi/2 - 1e-9)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ------------------------------------------------------------------ Fig. 2, left
a, th0 = 0.9, np.pi/3
rp = M + np.sqrt(M*M - a*a)
Delta = lambda r: r*r - 2*M*r + a*a
Sigma = lambda r: r*r + a*a*np.cos(th0)**2
r_start, r_end = rp + 0.12, 9.0
rr = np.linspace(r_start, r_end, 1500)
phi_p = solve_ivp(lambda r, p: [a/Delta(r)], (r_start, r_end), [0.0], t_eval=rr, rtol=1e-10, atol=1e-12).y[0]
phi_n = solve_ivp(lambda r, p: [a*(4*M*r - Sigma(r))/(Delta(r)*np.sqrt(calR(r, a, th0)))],
                  (r_start, r_end), [0.0], t_eval=rr, rtol=1e-10, atol=1e-12).y[0]
fig, ax = plt.subplots(figsize=SIZE)
tt = np.linspace(0, 2*np.pi, 400)
ax.fill(rp*np.cos(tt), rp*np.sin(tt), color="#d9d9d9", lw=0)
ax.plot(rp*np.cos(tt), rp*np.sin(tt), color=GREY, lw=0.8)
ax.plot(rr*np.cos(phi_p), rr*np.sin(phi_p), color=ORANGE, ls="--")
ax.plot(rr*np.cos(phi_n), rr*np.sin(phi_n), color=BLUE)
ax.plot([r_start], [0], "o", ms=3.5, color=INK)
r_turn = 2*M + np.sqrt(4*M*M - a*a*np.cos(th0)**2)       # d phi/dr = 0 on the non-principal ray
it = np.argmin(np.abs(rr - r_turn))
ax.plot([rr[it]*np.cos(phi_n[it])], [rr[it]*np.sin(phi_n[it])], "o", ms=4.5, mfc="white", mec=BLUE, mew=1.1)
for ph, col in ((phi_p, ORANGE), (phi_n, BLUE)):
    i = np.argmin(np.abs(rr - 6.0))
    ax.annotate("", xy=(rr[i+25]*np.cos(ph[i+25]), rr[i+25]*np.sin(ph[i+25])),
                xytext=(rr[i]*np.cos(ph[i]), rr[i]*np.sin(ph[i])),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, mutation_scale=9))
ax.text(-6.5, 5.2, "principal", color=INK, ha="left", va="center")
ax.text(2.3, 4.9, "non-principal", color=INK, ha="left", va="center")
ax.text(0, 0, r"$r<r_+$", color=INK, ha="center", va="center", fontsize=8)
ax.set_aspect("equal"); ax.set_xlim(-6.9, 6.3); ax.set_ylim(-2.5, 9.4)
ax.set_xlabel(r"$r\cos\phi/M$"); ax.set_ylabel(r"$r\sin\phi/M$")
save(fig, "fig2_left.pdf")

# ------------------------------------------------------------------ Fig. 2, right
aa = np.linspace(1e-3, 1.5, 400)
thc = np.degrees([theta_crit(v) for v in aa])
fig, ax = plt.subplots(figsize=SIZE)
ax.plot(aa, thc, color=BLUE); ax.plot(aa, 180 - thc, color=BLUE)
ax.axhline(90, color=ORANGE, ls="--")
ax.axvline(1.0, color=GREY, ls=":", lw=0.9)
ax.plot([1, 1], [30, 150], "o", ms=3.5, color=INK)
ax.text(1.03, 23, r"$\pi/6$", ha="left", va="center"); ax.text(1.03, 157.5, r"$5\pi/6$", ha="left", va="center")
ax.text(0.05, 96, "equator", ha="left", va="bottom")
ax.text(0.36, 36, "critical latitude", ha="left", va="bottom")
ax.text(0.36, 136, "critical latitude", ha="left", va="top")
ax.text(1.01, 3, r"$|a|=M$", ha="left", va="bottom", fontsize=8, color=INK)
ax.set_xlim(0, 1.5); ax.set_ylim(0, 180); ax.set_yticks([0, 30, 60, 90, 120, 150, 180])
ax.set_xlabel(r"$|a|/M$"); ax.set_ylabel(r"$\theta_0$ (degrees)")
save(fig, "fig2_right.pdf")

# ------------------------------------------------------------------ Fig. 3, left
a = 0.9
rp = M + np.sqrt(M*M - a*a)
fig, ax = plt.subplots(figsize=SIZE)
styles = {20: (AQUA, "-."), 45: (BLUE, "-"), 70: (ORANGE, "--")}
for deg, (col, ls) in styles.items():
    th = np.radians(deg); s, c = np.sin(th), np.cos(th)
    alpha = a*a*c*c
    rg = np.concatenate([np.linspace(rp, 6, 400), np.geomspace(6, 4000, 300)[1:]])
    mu_r = lambda x: 16*M*a**3*s*c*x/calR(x, a, th)**1.5
    mu = np.array([quad(mu_r, rp, x, epsabs=1e-13, epsrel=1e-12)[0] for x in rg])
    nu_w = (rg*rg + alpha)**2/calR(rg, a, th)
    ax.plot(mu, nu_w, color=col, ls=ls)
    for rm in (2.0, 3.0, 5.0):
        j = np.argmin(np.abs(rg - rm))
        ax.plot([mu[j]], [nu_w[j]], "o", ms=3.8, mfc="white", mec=col, mew=1.0)
        if deg == 45:
            ax.annotate(rf"$r={rm:.0f}M$", (mu[j], nu_w[j]), textcoords="offset points", xytext=(5, -9), fontsize=8)
    ax.plot([mu[0]], [nu_w[0]], "o", ms=3.5, color=INK)
ax.text(0.0045, 0.905, r"$\theta_0=20^\circ$", ha="left", va="bottom")
ax.text(0.006, 0.60, r"$45^\circ$", ha="left", va="bottom")
ax.text(0.012, 0.365, r"$70^\circ$", ha="left", va="bottom")
ax.axhline(1.0, color=GREY, ls=":", lw=0.9)
ax.set_xlim(-0.006, 0.155); ax.set_ylim(0.3, 1.04)
ax.set_xlabel(r"$\mu$"); ax.set_ylabel(r"$\nu\,\sin^2\theta_0$")
save(fig, "fig3_left.pdf")

# ------------------------------------------------------------------ Fig. 3, right
fig, ax = plt.subplots(figsize=SIZE)
xs = np.linspace(-3.6, 6.2, 6001)
thc = theta_crit(a)
cases = [(np.radians(20), AQUA, "-."), (thc, GREY, "-"), (np.radians(70), ORANGE, "--")]
for th, col, ls in cases:
    Rv = calR(xs, a, th)
    yv = np.sqrt(np.where(Rv >= 0, Rv, np.nan))/(xs*xs + M*M)      # ordinate y/(x^2 + M^2)
    ax.plot(xs, yv, color=col, ls=ls, lw=1.2); ax.plot(xs, -yv, color=col, ls=ls, lw=1.2)
    if col != GREY:
        m = xs >= rp
        ax.plot(xs[m], yv[m], color=col, ls="-", lw=2.6, solid_capstyle="butt")
xn = -np.sqrt(a*a*np.cos(thc)**2/3)
ax.plot([xn], [0], "o", ms=4.5, mfc="white", mec=INK, mew=1.0)
ax.annotate("node", (xn, 0), textcoords="offset points", xytext=(-16, -13), ha="center", fontsize=8)
ax.axvline(rp, color=GREY, ls=":", lw=0.9)
ax.text(rp + 0.1, -1.42, r"$r_+$", ha="left", va="bottom", fontsize=8.5)
ax.text(3.0, 1.33, r"$\theta_0=70^\circ$", ha="left", va="center")
ax.text(3.9, 0.78, r"$20^\circ$", ha="left", va="center")
ax.text(-1.25, 0.60, r"$\theta_{\rm c}$", ha="center", va="center")
ax.axhline(0, color=INK, lw=0.4)
ax.set_xlim(-3.6, 6.2); ax.set_ylim(-1.5, 1.5)
ax.set_xlabel(r"$x/M$"); ax.set_ylabel(r"$y/(x^2+M^2)$")
save(fig, "fig3_right.pdf")
print("figures written to", os.path.normpath(OUT))
