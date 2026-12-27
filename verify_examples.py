"""Checks of the worked examples of the article (equation numbers are those of the article).

1. Example 2, Eq. (11): quotient of Euclidean 3-space by the screw motion d_z + omega d_phi.
2. Example 3, Eqs. (44)-(47): the classical and the exact (finite level) metrics of the SL(2,R)/U(1)
   coset as metric quotients of SL(2,R) x R with a bi-invariant metric, in both signatures.
3. Eqs. (52)-(53): the subtracted Schwarzschild geometry as a reduction of AdS_3 x S^2.
4. Lemma 18: G' = L^{-T} G L^{-1} and equality of the horizontal forms for a random O(q,q) matrix.
Every line printed by this script must end with True or with a number at rounding level.
"""
import numpy as np
import sympy as sp
from scipy.linalg import expm


def base_metric(G, dfuncs):
    """Base metric of a metric submersion: its inverse is d(pi) G^{-1} d(pi)^T."""
    Ginv = G.inv()
    m = len(dfuncs)
    inv = sp.Matrix(m, m, lambda i, j: (dfuncs[i]*Ginv*dfuncs[j].T)[0])
    return inv.inv().applyfunc(sp.cancel)


# ---------------------------------------------------------------- 1. helical quotient, Eq. (11)
rho, om = sp.symbols('rho omega', positive=True)
G3 = sp.diag(1, rho**2, 1)                          # d rho^2 + rho^2 d phi^2 + dz^2 in (rho, phi, z)
hb = base_metric(G3, [sp.Matrix([[1, 0, 0]]), sp.Matrix([[0, 1, -om]])])   # invariants rho, psi = phi - omega z
print("1. (11) base metric = d rho^2 + rho^2/(1 + omega^2 rho^2) d psi^2:",
      hb[0, 0] == 1 and hb[0, 1] == 0 and sp.simplify(hb[1, 1] - rho**2/(1 + om**2*rho**2)) == 0)
K = sp.Matrix([0, om, 1])
print("   |K|^2 = 1 + omega^2 rho^2:", sp.simplify((K.T*G3*K)[0] - (1 + om**2*rho**2)) == 0)

# ---------------------------------------------------------------- 2. SL(2,R)/U(1), Eqs. (44)-(47)
J = np.array([[0.0, 1.0], [-1.0, 0.0]])            # j^2 = -1
S1 = np.array([[0.0, 1.0], [1.0, 0.0]])            # s^2 = +1, j s = - s j
S3 = np.array([[1.0, 0.0], [0.0, -1.0]])           # second symmetric generator


def num_metric(point, gens, h=1e-6):
    """(1/2) tr (x^{-1} dx)^2 for x = exp(q0 g0/2) exp(q1 g1/2) exp(q2 g2/2), by finite differences."""
    def xmat(q):
        return expm(q[0]*gens[0]/2) @ expm(q[1]*gens[1]/2) @ expm(q[2]*gens[2]/2)
    x0 = np.linalg.inv(xmat(point)); mc = []
    for i in range(3):
        dq = np.zeros(3); dq[i] = h
        mc.append(x0 @ (xmat(point + dq) - xmat(point - dq))/(2*h))
    return np.array([[0.5*np.trace(mc[i] @ mc[j]) for j in range(3)] for i in range(3)])


q0 = np.array([0.37, 0.83, -1.21]); c0 = np.cosh(q0[1])      # coordinates (theta_L, r, theta_R)
err_E = np.max(np.abs(num_metric(q0, [J, S1, J]) - 0.25*np.array([[-1, 0, -c0], [0, 1, 0], [-c0, 0, -1]])))
err_L = np.max(np.abs(num_metric(q0, [S3, S1, S3]) - 0.25*np.array([[1, 0, c0], [0, 1, 0], [c0, 0, 1]])))
print("2. (44) bi-invariant metric, compact outer generators: max error", err_E)
print("        bi-invariant metric, noncompact outer generators: max error", err_L)

c, lam, k = sp.symbols('c lambda k', positive=True)           # c = cosh r
S2 = (c - 1)/2                                               # sinh^2(r/2)
T2 = (c - 1)/(c + 1)                                         # tanh^2(r/2)
for sign, name in ((+1, "Euclidean"), (-1, "Lorentzian")):
    # coordinates (r, theta_L, theta_R, psi); sign = +1: metric (44); sign = -1: noncompact generators, -d psi^2
    G4 = sp.Matrix([[sp.Rational(1, 4), 0, 0, 0], [0, -sign*sp.Rational(1, 4), -sign*c/4, 0],
                    [0, -sign*c/4, -sign*sp.Rational(1, 4), 0], [0, 0, 0, sign]])
    hb = base_metric(G4, [sp.Matrix([[1, 0, 0, 0]]), sp.Matrix([[0, -lam, lam, 1]])])   # r, psi - lam (thL - thR)
    print(f"   {name}: (45) quotient metric = dr^2/4 + sign sinh^2(r/2)/(sinh^2(r/2) + 4 lam^2) d vartheta^2:",
          hb[0, 0] == sp.Rational(1, 4) and hb[0, 1] == 0 and sp.simplify(hb[1, 1] - sign*S2/(S2 + 4*lam**2)) == 0)
    print(f"   {name}: lam^2 = 1/4 gives tanh^2(r/2):", sp.simplify(hb[1, 1].subs(lam, sp.Rational(1, 2)) - sign*T2) == 0)
    print(f"   {name}: (46)-(47) lam^2 = 1/(4(1-2/k)) gives (1-2/k) tanh^2(r/2)/(1-(2/k) tanh^2(r/2)):",
          sp.simplify(hb[1, 1].subs(lam, 1/(2*sp.sqrt(1 - 2/k))) - sign*(1 - 2/k)*T2/(1 - (2/k)*T2)) == 0)
    xiL = sp.Matrix([0, 1, 0, lam]); xiR = sp.Matrix([0, 0, 1, -lam])
    gram = sp.Matrix([[(xiL.T*G4*xiL)[0], (xiL.T*G4*xiR)[0]], [(xiR.T*G4*xiL)[0], (xiR.T*G4*xiR)[0]]])
    print(f"   {name}: generators null iff lam^2 = 1/4:", sp.simplify(gram[0, 0] - sign*(lam**2 - sp.Rational(1, 4))) == 0,
          "| Gram determinant = -(c+1)(c+8 lam^2-1)/16:", sp.simplify(gram.det() + (c + 1)*(c + 8*lam**2 - 1)/16) == 0)

# ---------------------------------------------------------------- 3. subtracted Schwarzschild, Eqs. (52)-(53)
t, r, th, ph, z, M, vr = sp.symbols('t r theta phi z M varrho', positive=True)
Xr = r*(r - 2*M)
metric52 = lambda D0: sp.diag(-Xr/sp.sqrt(D0), sp.sqrt(D0)/Xr, sp.sqrt(D0), sp.sqrt(D0)*sp.sin(th)**2)   # (t, r, theta, phi)
schw = sp.diag(-(1 - 2*M/r), 1/(1 - 2*M/r), r**2, r**2*sp.sin(th)**2)
print("3. (52) with Delta_0 = r^4 is the Schwarzschild metric:", sp.simplify(metric52(r**4) - schw) == sp.zeros(4, 4))
Ws = 8*M**3*r
g5 = sp.diag(*[sp.simplify(e/sp.sqrt(Ws)) for e in metric52(Ws).diagonal()], r/(2*M))   # (t, r, theta, phi, z)
# pull back by r = 2M cosh^2(varrho)
sub = {r: 2*M*sp.cosh(vr)**2}
drdv = sp.diff(2*M*sp.cosh(vr)**2, vr)
lhs = [sp.simplify(g5[0, 0].subs(sub)), sp.simplify(g5[1, 1].subs(sub)*drdv**2), sp.simplify(g5[4, 4].subs(sub))]
rhs = [-4*sp.sinh(vr)**2/(16*M**2), 4, 4*sp.cosh(vr)**2/4]
print("   (53) AdS_3 part = 4 (d varrho^2 - sinh^2 dt^2/(16M^2) + cosh^2 dz^2/4):",
      all(sp.simplify(sp.expand_trig(a_ - b_).rewrite(sp.exp)) == 0 for a_, b_ in zip(lhs, rhs)),
      "| S^2 part is the unit sphere:", g5[2, 2] == 1 and sp.simplify(g5[3, 3] - sp.sin(th)**2) == 0)

# constant curvature -1/4 of the three-dimensional factor (anti-de Sitter space of radius 2)
tt, zz = sp.symbols('that zhat')
g3 = sp.diag(4, -4*sp.sinh(vr)**2, 4*sp.cosh(vr)**2); x3 = [vr, tt, zz]
gi3 = g3.inv()
Gam = [[[sum(gi3[a, d]*(sp.diff(g3[d, b], x3[c]) + sp.diff(g3[d, c], x3[b]) - sp.diff(g3[b, c], x3[d]))
             for d in range(3))/2 for c in range(3)] for b in range(3)] for a in range(3)]
def riem(a, b, c, d):          # R^a_{bcd}
    return (sp.diff(Gam[a][b][d], x3[c]) - sp.diff(Gam[a][b][c], x3[d])
            + sum(Gam[a][c][e]*Gam[e][b][d] - Gam[a][d][e]*Gam[e][b][c] for e in range(3)))
okc = all(sp.simplify(sum(g3[a, e]*riem(e, b, c, d) for e in range(3))
                      + sp.Rational(1, 4)*(g3[a, c]*g3[b, d] - g3[a, d]*g3[b, c])) == 0
          for a in range(3) for b in range(3) for c in range(3) for d in range(3))
print("   (53) the three-dimensional factor has constant curvature -1/4:", okc)

# ---------------------------------------------------------------- 4. Lemma 18
rng = np.random.default_rng(1)
nx, q = 4, 3
A = rng.normal(size=(q, q)); B = rng.normal(size=(q, q)); C = rng.normal(size=(q, q))
O = expm(0.3*np.block([[A, B - B.T], [C - C.T, -A.T]]))      # element of O(q,q) for the form [[0,1],[1,0]]
a_, b_, c_, d_ = O[:q, :q], O[:q, q:], O[q:, :q], O[q:, q:]
print("4. (49) relations: max error",
      max(np.max(np.abs(a_.T @ c_ + c_.T @ a_)), np.max(np.abs(b_.T @ d_ + d_.T @ b_)),
          np.max(np.abs(a_.T @ d_ + c_.T @ b_ - np.eye(q)))))
Gs = rng.normal(size=(nx + q, nx + q)); Gs = Gs + Gs.T + 6*np.eye(nx + q)
Bs = rng.normal(size=(nx + q, nx + q)); Bs = Bs - Bs.T
E = Gs + Bs
Z = np.zeros
A_ = np.block([[np.eye(nx), Z((nx, q))], [Z((q, nx)), a_]]); B_ = np.block([[Z((nx, nx)), Z((nx, q))], [Z((q, nx)), b_]])
C_ = np.block([[Z((nx, nx)), Z((nx, q))], [Z((q, nx)), c_]]); D_ = np.block([[np.eye(nx), Z((nx, q))], [Z((q, nx)), d_]])
L = C_ @ E + D_; Ep = (A_ @ E + B_) @ np.linalg.inv(L); Gp = (Ep + Ep.T)/2
hor = lambda Gm: Gm[:nx, :nx] - Gm[:nx, nx:] @ np.linalg.inv(Gm[nx:, nx:]) @ Gm[nx:, :nx]
print("   (50)-(51) max |G' - L^-T G L^-1| =", np.max(np.abs(Gp - np.linalg.inv(L).T @ Gs @ np.linalg.inv(L))),
      "| max |G'_hor - G_hor| =", np.max(np.abs(hor(Gp) - hor(Gs))))
