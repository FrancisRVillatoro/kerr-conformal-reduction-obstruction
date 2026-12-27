"""Symbolic verification of the formulas of Sec. V (the Kerr test), derived from the Kerr metric (3).

Equation numbers are those of the article. Notation: Sigma = r^2 + alpha, alpha = a^2 cos^2(theta0),
beta = 8 M a^2 sin^2(theta0), calR(r) = (r^2 + alpha)^2 + beta r, y^2 = calR(r),
mu = Gamma_12/Gamma_11, nu = det(Gamma)/Gamma_11^2, sigma = d nu/d mu.
Every line printed by this script must end with True.
"""
import sympy as sp

M, a, r, th, ell = sp.symbols('M a r theta ell', real=True)
sn, cs = sp.sin(th), sp.cos(th)
w = sn**2
alpha = a**2*cs**2
beta = 8*M*a**2*w
Sigma = r**2 + alpha
Delta = r**2 - 2*M*r + a**2

# Kerr metric (3) in the coordinates (t, r, theta, phi)
dt, dr, dth, dph = sp.symbols('dt dr dth dph')
ds2 = (-Delta/Sigma*(dt - a*w*dph)**2 + w/Sigma*((r**2 + a**2)*dph - a*dt)**2
       + Sigma*(dr**2/Delta + dth**2))
X = [dt, dr, dth, dph]
g = sp.Matrix(4, 4, lambda i, j: sp.Rational(1, 2)*sp.diff(sp.expand(ds2), X[i], X[j]))
ginv = sp.simplify(g.inv())
ok = lambda e: sp.simplify(e) == 0

# ---------------------------------------------------------------- Eq. (15)
pr, pth = sp.symbols('p_r p_theta', real=True)
p = sp.Matrix([-1, pr, pth, ell])
H2 = sp.simplify((p.T*ginv*p)[0]*Sigma)
H2_paper = Delta*pr**2 + pth**2 - (r**2 + a**2 - a*ell)**2/Delta + (ell - a*w)**2/w
print("(15) Hamiltonian 2 Sigma H:", ok(H2 - H2_paper))
print("     d/dtheta of its last term = -2 cos(theta) (ell^2 - a^2 sin^4)/sin^3:",
      ok(sp.diff((ell - a*w)**2/w, th) + 2*cs*(ell**2 - a**2*sn**4)/sn**3))

# ---------------------------------------------------------------- principal rays, ell = + a sin^2
vel = ginv*p
print("     principal rays: Sigma dr/dtau = +-Sigma:",
      ok(((r**2 + a**2 - a*ell)**2 - Delta*(ell - a*w)**2/w).subs(ell, a*w) - Sigma**2),
      "| dphi/dtau = a/Delta:", ok(vel[3].subs(ell, a*w) - a/Delta),
      "| dt/dtau = (r^2+a^2)/Delta:", ok(vel[0].subs(ell, a*w) - (r**2 + a**2)/Delta))
Up = sp.Matrix([a*w, 0, 0, 1])
print("     principal rays: g(U,U) = Sigma sin^2(theta0):", ok((Up.T*g*Up)[0] - w*Sigma))

# ---------------------------------------------------------------- Eqs. (16)-(18), non-principal rays
ellm = -a*w
R = sp.expand((r**2 + a**2 - a*ellm)**2 - 4*a**2*w*Delta)
print("(18) calR = (r^2 + alpha)^2 + beta r:", ok(R - (Sigma**2 + beta*r)))
print("(17) Sigma dphi/dtau = a (4 M r - Sigma)/Delta:", ok(vel[3].subs(ell, ellm)*Sigma - a*(4*M*r - Sigma)/Delta))

# ---------------------------------------------------------------- Eqs. (19)-(20)
al, be, x = sp.symbols('alpha beta x')
Rg = (x**2 + al)**2 + be*x
print("(19) disc = beta^2 (256 alpha^3 - 27 beta^2):",
      sp.expand(sp.discriminant(Rg, x) - be**2*(256*al**3 - 27*be**2)) == 0)
print("(19) 256 alpha^3 - 27 beta^2 = 64 a^4 (4 a^2 cos^6 - 27 M^2 sin^4):",
      ok(256*alpha**3 - 27*beta**2 - 64*a**4*(4*a**2*cs**6 - 27*M**2*sn**4)))
k = sp.Symbol('k', positive=True)
print("     critical latitudes (alpha = 3k^2, beta = 16k^3): calR = (x+k)^2 (x^2 - 2kx + 9k^2):",
      sp.expand(Rg.subs({al: 3*k**2, be: 16*k**3}) - (x + k)**2*(x**2 - 2*k*x + 9*k**2)) == 0)
print("     extremal case |a| = M: critical latitude pi/6:",
      ok((4*a**2*cs**6 - 27*M**2*sn**4).subs({th: sp.pi/6, a: M})))

# ---------------------------------------------------------------- Eqs. (21)-(25)
U = sp.Matrix([ellm, 0, 0, 1]); Xth = sp.Matrix([0, 0, 1, 0])
print("(23) g(U,U) = sin^2 calR/Sigma:", ok((U.T*g*U)[0] - w*R/Sigma),
      "| g(U,d_theta) = 0:", ok((U.T*g*Xth)[0]), "| g(d_theta,d_theta) = Sigma:", ok((Xth.T*g*Xth)[0] - Sigma))
y = sp.sqrt(R)
dphidr = a*(4*M*r - Sigma)/(Delta*y)
mu_r = sp.diff(dphidr, th)                    # derivative along the family of rays, ell = -a sin^2(theta) on each
print("(24) d mu/dr = 16 M a^3 sin cos r/y^3:", ok(mu_r - 16*M*a**3*sn*cs*r/y**3))
nu = Sigma**2/(w*R)
nu_r = sp.diff(nu, r)
print("(24) d nu/dr = 8 M a^2 Sigma (3r^2 - alpha)/calR^2:", ok(nu_r - 8*M*a**2*Sigma*(3*r**2 - alpha)/R**2))
sigma = nu_r/mu_r
print("(25) sigma = Sigma (3r^2 - alpha)/(2 a sin cos r y):", ok(sigma - Sigma*(3*r**2 - alpha)/(2*a*sn*cs*r*y)))

# ---------------------------------------------------------------- Eqs. (26)-(27)
xi1 = beta*w*nu/(1 - w*nu)
xi2 = 4*alpha*sigma**2/nu
print("(26) xi1 = (r^2+alpha)^2/r:", ok(xi1 - Sigma**2/r), "| xi2 = (3r^2-alpha)^2/r^2:", ok(xi2 - (3*r**2 - alpha)**2/r**2))
rs, als = sp.symbols('r alpha', positive=True)
xi1c = (rs**2 + als)**2/rs; xi2c = (3*rs**2 - als)**2/rs**2
r2 = (81*xi1c**2 - 80*als**2*xi2c - 768*als**3)/(xi2c*(xi2c + 48*als))
print("(27) r^2 = (81 xi1^2 - 80 alpha^2 xi2 - 768 alpha^3)/(xi2 (xi2 + 48 alpha)):", sp.cancel(r2 - rs**2) == 0)
print("(27) xi2 + 48 alpha = (9 r^4 + 42 alpha r^2 + alpha^2)/r^2:",
      sp.cancel(xi2c + 48*als - (9*rs**4 + 42*als*rs**2 + als**2)/rs**2) == 0)

# ---------------------------------------------------------------- Eqs. (28)-(32), zero rotation
l = sp.symbols('ell_0', positive=True)
g0 = g.subs(a, 0)
ginv0 = ginv.subs(a, 0)
p0 = sp.Matrix([-1, pr, 0, l])
con = sp.simplify(((p0.T*ginv0*p0)[0]).subs(th, sp.pi/2))
R0 = r**4 - l**2*r*(r - 2*M)
print("(28) null constraint on the equator: (r^2 dr/dtau)^2 = calR0:",
      ok(sp.solve(con, pr**2)[0]*(r**2 - 2*M*r)**2 - R0))
print("(28) discriminant of calR0 = 16 M^2 ell^8 (ell^2 - 27 M^2):",
      ok(sp.discriminant(R0, r) - 16*M**2*l**8*(l**2 - 27*M**2)))
print("(28) minimum of calR0/r on r > 0 is 2 ell^2 (9M - sqrt(3) ell)/9:",
      ok((r**3 - l**2*r + 2*M*l**2).subs(r, l/sp.sqrt(3)) - 2*l**2*(9*M - sp.sqrt(3)*l)/9))
U0 = sp.Matrix([l, 0, 0, 1])
print("(30) g(U,U) = calR0/r^2 on the equator:", ok(((U0.T*g0*U0)[0]).subs(th, sp.pi/2) - R0/r**2))
ph = sp.symbols('phi', real=True)
G11, G12, G22 = r**2*sp.cos(ph)**2, r**2*sp.sin(ph)*sp.cos(ph), R0/r**2 + r**2*sp.sin(ph)**2
mu0 = G12/G11; nu0 = (G11*G22 - G12**2)/G11**2
print("(30) mu = tan(phi):", ok(mu0 - sp.tan(ph)), "| nu/(1+mu^2) = calR0/r^4:", ok(nu0/(1 + mu0**2) - R0/r**4))
nuh = R0/r**4
mu, y0 = sp.symbols('mu y_0')
sig_h = sp.diff(nuh, r)/((1 + mu**2)*l/y0)
print("(30) sigma_hat = 2 ell (r - 3M) y/((1+mu^2) r^4):", ok(sig_h - 2*l*(r - 3*M)*y0/((1 + mu**2)*r**4)))
xi0 = sp.simplify(((1 + mu**2)**2*sig_h**2/(4*l**2*nuh)).subs(y0, sp.sqrt(R0)))
print("(31) xi0 = (r - 3M)^2/r^4:", ok(xi0 - (r - 3*M)**2/r**4))
xx = M/r
pp = M**2*(nuh - 1)/l**2
print("(31) p = x^2 (2x - 1):", ok(pp - xx**2*(2*xx - 1)))
bb = 4*M**2*(r - 3*M)**2/r**4 + 3*pp
print("(32) M/r = (p + (36p+1) b)/(2b + 648 p^2 + 18 p):", ok((pp + (36*pp + 1)*bb)/(2*bb + 648*pp**2 + 18*pp) - xx))
X_ = sp.symbols('X')
den = (2*bb + 648*pp**2 + 18*pp).subs(r, M/X_)
print("(32) denominator = 16 x^2 (3x - 1)(54 x^3 - 36 x^2 + 3x + 1):",
      ok(den - 16*X_**2*(3*X_ - 1)*(54*X_**3 - 36*X_**2 + 3*X_ + 1)))

# ---------------------------------------------------------------- Eq. (40), Euclidean signature a = i a_E
aE = sp.symbols('a_E', positive=True)
RE = (Sigma**2 + beta*r).subs(a, sp.I*aE)
DE = r**2 - 2*M*r - aE**2
print("(40) calR = (r^2 - aE^2 - aE^2 sin^2)^2 + 4 aE^2 sin^2 Delta_E:",
      ok(RE - ((r**2 - aE**2 - aE**2*w)**2 + 4*aE**2*w*DE)))
