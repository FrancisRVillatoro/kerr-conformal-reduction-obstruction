"""Numerical check of the Gram data of Sec. V D, Eqs. (23)-(24), on an actual Kerr ray.

Null geodesics of the non-principal constant-latitude cone (ell = -a sin^2 theta0) are integrated from
Hamilton's equations. The Jacobi field X is obtained by finite differences in the initial latitude at
fixed affine parameter, and the Gram matrix of (U, X) is compared with the closed forms
    mu = int_{r0}^{r} 16 M a^3 sin(theta0) cos(theta0) r'/calR(r')^{3/2} dr',   nu = Sigma^2/(sin^2(theta0) calR).
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, quad

Mv, av, th0, r0 = 1.0, 0.7, 1.0, 4.0

t, r, th, ph, pt, pr, pth, pph = sp.symbols('t r th ph pt pr pth pph', real=True)
M, a = sp.symbols('M a', positive=True)
w = sp.sin(th)**2
Sigma = r**2 + a**2*sp.cos(th)**2
Delta = r**2 - 2*M*r + a**2
dt, dr, dth, dph = sp.symbols('dt dr dth dph')
ds2 = (-Delta/Sigma*(dt - a*w*dph)**2 + w/Sigma*((r**2 + a**2)*dph - a*dt)**2 + Sigma*(dr**2/Delta + dth**2))
X = [dt, dr, dth, dph]
g = sp.Matrix(4, 4, lambda i, j: sp.Rational(1, 2)*sp.diff(sp.expand(ds2), X[i], X[j]))
ginv = sp.simplify(g.inv())
p = sp.Matrix([pt, pr, pth, pph])
H = sp.Rational(1, 2)*(p.T*ginv*p)[0]
q = [t, r, th, ph]
sub = {M: Mv, a: av}
rhs = sp.lambdify([t, r, th, ph, pt, pr, pth, pph],
                  [sp.diff(H, pi).subs(sub) for pi in p] + [(-sp.diff(H, qi)).subs(sub) for qi in q], 'numpy')
Hn = sp.lambdify([t, r, th, ph, pt, pr, pth, pph], H.subs(sub), 'numpy')
gn = sp.lambdify([r, th], g.subs(sub), 'numpy')

def calR(rv, thv):
    alpha = av**2*np.cos(thv)**2
    beta = 8*Mv*av**2*np.sin(thv)**2
    return (rv**2 + alpha)**2 + beta*rv

def ray(theta, taus):
    y0 = np.sqrt(calR(r0, theta))
    D0 = r0**2 - 2*Mv*r0 + av**2
    init = [0.0, r0, theta, 0.0, -1.0, y0/D0, 0.0, -av*np.sin(theta)**2]
    return solve_ivp(lambda s, u: rhs(*u), (0, taus[-1]), init, t_eval=taus,
                     method='DOP853', rtol=1e-13, atol=1e-14).y

taus = np.linspace(0.0, 3.0, 7)
u0 = ray(th0, taus)
print("max |theta - theta0| along the ray:", np.max(np.abs(u0[2] - th0)))
print("max |H| (null constraint):", np.max(np.abs(Hn(*u0))))
eps = 1e-5
Xf = (ray(th0 + eps, taus)[:4] - ray(th0 - eps, taus)[:4])/(2*eps)
ell0 = -av*np.sin(th0)**2
print(" tau     r          mu (numerical)   mu (formula)     nu (numerical)   nu (formula)")
for k in range(1, len(taus)):
    rk = u0[1, k]
    gk = np.array(gn(rk, u0[2, k]), dtype=float)
    U = np.array([ell0, 0.0, 0.0, 1.0]); Xk = Xf[:, k]
    G11, G12, G22 = U @ gk @ U, U @ gk @ Xk, Xk @ gk @ Xk
    mu_f = quad(lambda s: 16*Mv*av**3*np.sin(th0)*np.cos(th0)*s/calR(s, th0)**1.5, r0, rk, epsabs=1e-14, epsrel=1e-13)[0]
    nu_f = (rk**2 + av**2*np.cos(th0)**2)**2/(np.sin(th0)**2*calR(rk, th0))
    print(f"{taus[k]:5.2f} {rk:10.6f} {G12/G11: .9e} {mu_f: .9e} {(G11*G22 - G12**2)/G11**2: .9e} {nu_f: .9e}")
