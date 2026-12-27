"""Symbolic checks of the supplementary material (equation numbers S1-S11 are those of the supplement).

S1. Rays on which the test fails (principal rays, equatorial rays, critical latitudes).
S2. The equation 2 f' calR - f calR' = 2 kappa r has no polynomial solution of degree <= 2.
S3. Kretschmann scalar of the Kerr metric, separated equations of motion and expansion of the affine
    parameter at a collision point r = u.
Every line printed by this script must end with True.
"""
import sympy as sp

ok = lambda e: sp.simplify(e) == 0

# ---------------------------------------------------------------- S1, equatorial rays
r, M, a = sp.symbols('r M a', positive=True)
beta_eq = 8*M*a**2
print("S1  equator: nu = r^3/(r^3 + 8 M a^2) and d nu/dr > 0:",
      ok(r**4/(r**4 + beta_eq*r) - r**3/(r**3 + beta_eq)),
      ok(sp.diff(r**3/(r**3 + beta_eq), r) - 3*beta_eq*r**2/(r**3 + beta_eq)**2))

# ---------------------------------------------------------------- S1, critical latitudes, Eqs. (S2)-(S5)
v, k = sp.symbols('v k', positive=True)
alpha, beta = 3*k**2, 16*k**3
print("(S2) 256 alpha^3 = 27 beta^2 for alpha = 3k^2, beta = 16k^3:", ok(256*alpha**3 - 27*beta**2))
x = sp.symbols('x')
print("(S2) calR = (r+k)^2 (r^2 - 2kr + 9k^2):",
      sp.expand((x**2 + alpha)**2 + beta*x - (x + k)**2*(x**2 - 2*k*x + 9*k**2)) == 0)
rv = k*(1 + v - 2/v)
sqQ = k*(v + 2/v)
print("(S3) Q(r(v)) = k^2 (v + 2/v)^2:", ok(sqQ**2 - (rv**2 - 2*k*rv + 9*k**2)),
      "| v = (sqrt(Q) + r - k)/(2k):", ok((sqQ + rv - k)/(2*k) - v),
      "| r > 0 iff (v+2)(v-1) > 0:", ok(rv*v/k - (v + 2)*(v - 1)))
dmu_dv = sp.simplify(rv/((rv + k)*sqQ)**3*sp.diff(rv, v))         # (1/kappa) d mu/dv on the outgoing sheet
claim = v**3*(v - 1)*(v + 2)/((v**2 + 2)**2*(v**2 + 2*v - 2)**3)
print("(S4) (k^4/kappa) d mu/dv:", ok(dmu_dv*k**4 - claim))
s = sp.log((v + 1 - sp.sqrt(3))/(v + 1 + sp.sqrt(3)))
prim = (5*v**5 + 15*v**4 - 26*v**2 + 4*v + 8)/(144*(v**2 + 2)*(v**2 + 2*v - 2)**2) + 5*sp.sqrt(3)/864*s
print("(S5) the primitive differentiates to (S4):", ok(sp.diff(prim, v) - claim),
      "| ds/dv = 2 sqrt(3)/(v^2 + 2v - 2):", ok(sp.diff(s, v) - 2*sp.sqrt(3)/(v**2 + 2*v - 2)))
zz = sp.symbols('z', positive=True)
vz = sp.solve(sp.Eq(zz, (v + 1 - sp.sqrt(3))/(v + 1 + sp.sqrt(3))), v)[0]
print("     v is a rational function of exp(s):", vz.is_rational_function(zz))

# ---------------------------------------------------------------- S2, Eq. (S6)
f0, f1, f2, al, be, kap = sp.symbols('f0 f1 f2 alpha beta kappa')
f = f2*x**2 + f1*x + f0
R = (x**2 + al)**2 + be*x
lhs = sp.Poly(sp.expand(2*sp.diff(f, x)*R - f*sp.diff(R, x)), x)
print("(S6) coefficients of r^5, r^4, r^3, r^2 are 0, -2 f1, 4 alpha f2 - 4 f0, 3 beta f2:",
      lhs.coeff_monomial(x**5) == 0, ok(lhs.coeff_monomial(x**4) + 2*f1),
      ok(lhs.coeff_monomial(x**3) - (4*al*f2 - 4*f0)), ok(lhs.coeff_monomial(x**2).subs(f1, 0) - 3*be*f2))
yy = sp.sqrt(R)
print("(S6) d(f/y)/dr = (2 f' calR - f calR')/(2 y^3):",
      ok(sp.diff(f/yy, x) - (2*sp.diff(f, x)*R - f*sp.diff(R, x))/(2*yy**3)))

# ---------------------------------------------------------------- S3, Eq. (S7): Kretschmann scalar
ra, aa, th = sp.symbols('r a theta', real=True)
Mm = sp.symbols('M', positive=True)
u = sp.I*aa*sp.cos(th)
Sig = ra**2 + aa**2*sp.cos(th)**2
K_std = 48*Mm**2*(ra**2 - aa**2*sp.cos(th)**2)*(Sig**2 - 16*aa**2*ra**2*sp.cos(th)**2)/Sig**6
print("(S7) 24 M^2 [(r-u)^-6 + (r+u)^-6] equals the standard expression of the Kretschmann scalar of Kerr:",
      ok(24*Mm**2*((ra - u)**-6 + (ra + u)**-6) - K_std))

# ---------------------------------------------------------------- S3, Eqs. (S8)-(S11)
rp, rm, q, z = sp.symbols('r_p r_m q z')
a2 = rp*rm                                           # r_+ r_- = a^2, r_+ + r_- = 2M
P = (z - rp)**2*(z - rm)*(z + rp)
Th = (z**2 + a2)*(z**2 - rp**2)
Dz = z**2 - (rp + rm)*z + a2
print("(S9) P(r) = Delta (r^2 - r_+^2):", sp.expand(P - Dz*(z**2 - rp**2)) == 0)
cth = sp.symbols('c')                                # c = cos(theta), u = i a c, u'^2 = -a^2 (1-c^2) p_theta^2
print("(S9) Theta(u) = -a^2 sin^2(theta) (r_+^2 - u^2) for u = i a cos(theta):",
      sp.expand(Th.subs(z, sp.I*sp.sqrt(a2)*cth) + a2*(1 - cth**2)*(rp**2 + a2*cth**2)) == 0)
zt = sp.symbols('zeta')
rz = rp + 1/zt
print("     zeta = 1/(r - r_+): zeta'^2 = (1 + 2 r_+ zeta)(1 + (r_+ - r_-) zeta):",
      ok(P.subs(z, rz)*zt**4 - (1 + 2*rp*zt)*(1 + (rp - rm)*zt)))
lam, e1, e2 = sp.symbols('lambda e1 e2', positive=True)
zs = ((e1 - e2)*sp.cosh(sp.sqrt(e1*e2)*lam) - (e1 + e2))/(2*e1*e2)
print("     hyperbolic-cosine solution:", ok(sp.diff(zs, lam)**2 - (1 + e1*zs)*(1 + e2*zs)),
      "| extremal solution:", ok(sp.diff(e1*lam**2/4 - 1/e1, lam)**2 - (1 + e1*(e1*lam**2/4 - 1/e1))))
Mq = (rp + rm)/2
PT = sp.expand(P - Th)
print("(S10) P - Theta = -2M z (z^2 - r_+^2):", sp.expand(PT + 2*Mq*z*(z**2 - rp**2)) == 0)
print("      (P - Theta)(q) - q (P - Theta)'(q) = 4 M q^3:",
      sp.expand(PT.subs(z, q) - q*sp.diff(PT, z).subs(z, q) - 4*Mq*q**3) == 0)
# expansion of tau - tau_* in x = r - u: d tau/dx = x H(x), H = (r+u)/(r'-u')
xs, H0, H1, vs, Ms = sp.symbols('x H0 H1 v_s M', positive=True)
tau = sp.integrate(xs*(H0 + H1*xs), xs)
tau_claim = (q/vs)*xs**2*(1 + 4*Ms*q**2/(3*vs**2)*xs)
print("(S11) tau - tau_* = (q/v) x^2 (1 + 4 M q^2 x/(3 v^2)) with H(0) = 2q/v, H'(0)/H(0) = 2 M q^2/v^2:",
      ok(tau.subs({H0: 2*q/vs, H1: (2*q/vs)*(2*Ms*q**2/vs**2)}) - tau_claim))
ser = sp.series((1 + 4*Ms*q**2/(3*vs**2)*xs)**-3, xs, 0, 2).removeO()     # (tau - tau_*)^-3 = (v/q)^3 x^-6 ser
print("      leading pole 24 M^2 (q/v)^3 (tau - tau_*)^-3 = 24 M^2 x^-6 - 96 M^3 q^2 v^-2 x^-5 + ...:",
      ok(24*Ms**2*ser.coeff(xs, 0) - 24*Ms**2), ok(24*Ms**2*ser.coeff(xs, 1) + 96*Ms**3*q**2/vs**2))
