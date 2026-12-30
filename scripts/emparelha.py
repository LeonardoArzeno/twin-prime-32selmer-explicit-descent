"""Emparelhamento 8x2:  CT_32(E_p) = prod_v prod_{u|v} ( q_j(r(y_v)) * w(y_v), gamma )_{Omega'_u}.

Pecas (todas conferidas por igualdade exata onde indicado):
  - eps_theta(data, K): qual sinal eps corresponde a T'_theta (resolvente de Ferrari, como em run_16selmer.py);
  - quadrica_w(...): w(y) K-racional com k*f_K(r(y)) = w(y)^2 em C_8^sinal;
  - plano_tangente(...): q_j(x) = sum t_i q_i(x), com div_0 = d_K + 2 r_j em D_2;
  - pontos locais de C_8 (c8_local) e simbolos de Hilbert em Omega'."""
import sys, math, time, itertools
from cypari import pari
from nf_util import alg, tam
from run_16selmer import MONOMS2, eval_qvec


# ---------------------------------------------------------------- aritmetica de L2 = K(t), t^2 = beta
class L2:
    def __init__(self, beta):
        self.beta = beta
    def mul(self, x, y):
        return (x[0]*y[0] + self.beta*x[1]*y[1], x[0]*y[1] + x[1]*y[0])
    def inv(self, x):
        n = x[0]*x[0] - self.beta*x[1]*x[1]
        return (x[0]/n, -x[1]/n)
    def add(self, x, y):
        return (x[0]+y[0], x[1]+y[1])
    def conj(self, x):
        return (x[0], -x[1])
    def esc(self, a, x):
        return (a*x[0], a*x[1])


def M2_para_uv(coefs4, dr, di, beta):
    """coefs4 = coeficientes (m0..m3) de um elemento de M_2 na base y^k. Devolve (U, V) em L2^2: el = U + i V."""
    m0, m1, m2, m3 = coefs4
    c0, c1, c2, c3 = m0 + dr*m2, di*m2, m1 + dr*m3, di*m3
    return (c0, c2/2 - c3*di/beta), (c1, c3/2 + c2*di/beta)


def N_sigma(coefs4, dr, di, L):
    U, V = M2_para_uv(coefs4, dr, di, L.beta)
    return L.add(L.mul(U, U), L.mul(V, V))


def coefs_M2(el):
    l = pari.lift(el)
    return [pari.polcoef(l, k) for k in range(4)]


# ---------------------------------------------------------------- qual eps e' theta
def eps_theta(data, w_K):
    sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
    from test_16selmer_v2 import zi_sq
    p, q, dr, di = data["p"], data["q"], data["dr"], data["di"]
    M1, M2 = data["M1"], data["M2"]
    Q1, Q2 = data["C3_data"][0], data["C3_data"][1]
    c2_q = 4*Q1[0]*Q1[2] - Q1[1]*Q1[1]
    c1_q = 4*Q1[0]*Q2[2] + 4*Q2[0]*Q1[2] - 2*Q1[1]*Q2[1]
    c0_q = 4*Q2[0]*Q2[2] - Q2[1]*Q2[1]
    disc_q = c1_q*c1_q - 4*c2_q*c0_q
    sqrt_ratio = zi_sq(disc_q / pari(f"{dr} + ({di})*I"))
    assert sqrt_ratio is not None
    pol_M2 = data["pol_M2"]
    s_el = pari(f"Mod(y, {pol_M2})")
    i_M2 = (s_el*s_el - dr)/di
    zM = lambda z: pari.real(z) + pari.imag(z)*i_M2
    lam1 = (-zM(c1_q) + zM(sqrt_ratio)*s_el) / (2*zM(c2_q))
    F_pol = pari.matdet(pari.matrix(4, 4, [M1[r][c]*pari("X") + M2[r][c] for r in range(4) for c in range(4)]))
    aF, bF, cF, dF, eF = [pari.polcoef(F_pol, 4-k) for k in range(5)]
    IF = 12*aF*eF - 3*bF*dF + cF*cF
    JF = 72*aF*cF*eF - 27*aF*dF*dF - 27*bF*bF*eF + 9*bF*cF*dF - 2*cF*cF*cF
    IE = 16*(4*(p+2)**2 - 3*q*q)
    JE = 128*(p+2)*(9*q*q - 8*(p+2)**2)
    scale = (JF*IE)/(JE*IF)
    phi0 = -8*(p+2)*scale
    phiK = (4*(p+2) + 24*w_K)*scale
    assert phi0**3 - 3*IF*phi0 + JF == 0 and phiK**3 - 3*IF*phiK + JF == 0
    sum0 = 2*pari.real(c0_q/c2_q)
    chk = 3*aF*sum0 - cF
    assert chk == phi0 or -chk == phi0
    sg = 1 if chk == phi0 else -1
    achados = []
    for eps in (1, -1):
        beta = 2*(dr + eps*w_K)
        U, V = M2_para_uv(coefs_M2(lam1), dr, di, beta)
        sum_pair = 2*(U[0]*U[0] + beta*U[1]*U[1] + V[0]*V[0] + beta*V[1]*V[1])
        if sg*(3*aF*sum_pair - cF) == phiK:
            achados.append(eps)
    assert len(achados) == 1, f"eps de theta ambiguo: {achados}"
    return achados[0]


# ---------------------------------------------------------------- w(y)
def prepara_w(data, o, xi, eps, sinal):
    """Devolve (k, avalia_w) com k em K e avalia_w(y) em K tal que k * f_K(r(y)) = w(y)^2 em C_8^{sinal}."""
    dr, di = data["dr"], data["di"]
    L = L2(o["beta2"])
    n_xi = N_sigma(coefs_M2(xi), dr, di, L)
    X = (o["r"], o["s"])
    c = o["c_val"]
    Nxi = pari.norm(xi)
    a2 = Nxi / data["c_Q"]
    a_xi = pari(math.isqrt(int(pari.numerator(a2)))) / pari(math.isqrt(int(pari.denominator(a2))))
    assert a_xi*a_xi == a2
    m = sinal * c * o["t0"] * a_xi
    Xn = L.mul(X, n_xi)
    # N(X n_xi) = m^2 (confere c_val = c_Q e a normalizacao)
    assert Xn[0]*Xn[0] - L.beta*Xn[1]*Xn[1] == m*m, "N(X n_xi) != m^2"
    tau = (Xn[0] + m, Xn[1])
    if tau[0] == 0 and tau[1] == 0:
        raise RuntimeError("tau = 0")
    tau_inv = L.inv(tau)
    kk = L.mul(Xn, L.mul(tau_inv, tau_inv))
    assert kk[1] == 0, "k nao esta em K"
    k = kk[0]

    def avalia_w(y, Lx=L, Xn_=Xn, m_=m, tau_inv_=tau_inv, conv=lambda a: a):
        Z13 = N_sigma(list(y), dr, di, Lx)
        W = Lx.add(Lx.mul(Xn_, Z13), Lx.esc(m_, Lx.conj(Z13)))
        wv = Lx.mul(W, tau_inv_)
        return wv
    return k, a_xi, m, avalia_w, dict(L=L, Xn=Xn, tau_inv=tau_inv)


# ---------------------------------------------------------------- plano tangente
def plano_tangente(st, j, ks, u):
    """t_i em Omega' com T(m) = sum t_i m_i tangente ao cone j no ponto u da conica (ordem ks)."""
    lams, Vs, S0o = st["lams"], st["Vs"], st["S0o"]
    t = [pari.Mod(0, st["P8"])]*4
    for k, uk in zip(ks, u):
        SV = [sum(S0o[i][c]*Vs[k][c] for c in range(4)) for i in range(4)]
        fator = (lams[j] - lams[k])*uk
        t = [t[i] + fator*SV[i] for i in range(4)]
    return t


def hilbert_Om(Om, x, gam, v):
    prod = 1
    for P in pari.idealprimedec(Om, v):
        prod *= int(pari.nfhilbert(Om, x, gam, P))
    return prod
