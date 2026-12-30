#!/usr/bin/env python3
"""
run_32selmer.py -- nivel B_theta para o 32-Selmer de E_p (29/12/2026).

Passo A (este arquivo, por enquanto): a partir de D_2, ell1, Q, xi (stamminger_C8.py)
constroi sobre K = Q(sqrt(2p)):
  beta2, f_1 = ell_s * ell_sbar = A + t B  (t^2 = beta2),  A^2 - beta2 B^2 = c_val Q^2 (mod I(D_2)),
  X = r + t s  com N(X) = c_val t0^2,
  f_K = Tr(X f_1) + 2 c_val t0 Q,   identidade  f_K * X f_1 = (X f_1 + c_val t0 Q)^2 (mod I(D_2)).
Tudo conferido por igualdade exata.
"""
import sys, math, time
sys.path.insert(0, r"C:\Users\Leo\Desktop\rieman\selmer_16_32_2026-12-27")
sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
sys.set_int_max_str_digits(0)
from cypari import pari
from run_16selmer import (MONOMS2, mul_qvec, eval_qvec, check_in_ideal_deg4, solve_diag_conic_K)
from stamminger_C8 import build_D2_and_ell1, compute_fake_8selmer
from nf_util import reduz_mod_quadrados, digitos, reduz_base_K


def nivel_K(data):
    """Objetos sobre K para o D_2 de `data` (usa o MESMO ell1 que define C_8)."""
    p, q = data["p"], data["q"]
    dr, di = data["dr"], data["di"]
    M1, M2 = data["M1"], data["M2"]
    f2_q, g2_q, Q_vec, ell1 = data["f2_q"], data["g2_q"], data["Q_vec"], data["ell1"]
    K_bnf = pari.bnfinit(f"w^2 - {2*p}", 1)
    w_K = pari(f"Mod(w, w^2 - {2*p})")

    def M2_to_c0123(el):
        l = pari.lift(el)
        m0, m1, m2, m3 = [pari.polcoef(l, k) for k in range(4)]
        return m0 + dr*m2, di*m2, m1 + dr*m3, di*m3

    def M2_to_L2_uv(el, beta2):
        c0, c1, c2, c3 = M2_to_c0123(el)
        return c0, c2/2 - c3*di/beta2, c1, c3/2 + c2*di/beta2

    polL2 = pari(f"v^4 - {4*dr}*v^2 - {4*di*di}")
    L2_bnf = pari.bnfinit(polL2, 1)
    vL = pari.Mod(pari("v"), polL2)
    out = {}
    for eps in (1, -1):
        beta2 = 2 * (dr + eps * w_K)
        uv = [M2_to_L2_uv(ell1[k], beta2) for k in range(4)]
        A_q, B_q = [pari(0)]*10, [pari(0)]*10
        for idx, (j, k) in enumerate(MONOMS2):
            u0j, u1j, v0j, v1j = uv[j]; u0k, u1k, v0k, v1k = uv[k]
            a_part = u0j*u0k + beta2*u1j*u1k + v0j*v0k + beta2*v1j*v1k
            b_part = u0j*u1k + u1j*u0k + v0j*v1k + v1j*v0k
            mult = 1 if j == k else 2
            A_q[idx], B_q[idx] = mult*a_part, mult*b_part
        rhs4 = [x - beta2*y for x, y in zip(mul_qvec(A_q, A_q), mul_qvec(B_q, B_q))]
        Q_sq4 = mul_qvec(Q_vec, Q_vec)
        cols = [Q_sq4]
        for base in (f2_q, g2_q):
            for k in range(10):
                ek = [pari(1 if j == k else 0) for j in range(10)]
                cols.append(mul_qvec(base, ek))
        M_hom = pari.matrix(35, 22, [cols[c][r] if c < 21 else -rhs4[r] for r in range(35) for c in range(22)])
        ker = pari.matker(M_hom)
        c_val = None
        for col in range(len(ker)):
            if ker[col][21] != 0:
                c_val = ker[col][0] / ker[col][21]
        if c_val is None or c_val == 0:
            out[eps] = None
            continue
        assert check_in_ideal_deg4([rhs4[r] - c_val*Q_sq4[r] for r in range(35)], f2_q, g2_q)
        r_K, s_K, t0_K = solve_diag_conic_K(K_bnf, beta2, c_val)
        assert r_K*r_K - beta2*s_K*s_K == c_val*t0_K*t0_K
        # X = r + s v em L2 = Q[v]/(v^4 - 4 dr v^2 - 4 di^2), reduzido modulo quadrados de L2
        wL = eps*(vL*vL - 2*dr)/2
        K2L = lambda a_: pari.polcoef(pari.lift(a_), 0) + pari.polcoef(pari.lift(a_), 1)*wL
        X = K2L(r_K) + K2L(s_K)*vL
        Xr, _ = reduz_mod_quadrados(L2_bnf, X)
        a0, a1, a2, a3 = [pari.polcoef(pari.lift(Xr), k) for k in range(4)]
        r_K = a0 + 2*dr*a2 + 2*eps*a2*w_K
        s_K = a1 + 2*dr*a3 + 2*eps*a3*w_K
        t2 = (r_K*r_K - beta2*s_K*s_K)/c_val
        rts = pari.nfroots(K_bnf, pari("x^2") - pari.lift(t2))
        assert len(rts) >= 1, "N(X reduzido)/c nao e quadrado em K"
        t0_K = pari.Mod(pari.lift(rts[0]), K_bnf[6][0])
        assert r_K*r_K - beta2*s_K*s_K == c_val*t0_K*t0_K
        fK = [2*(r_K*A_q[m] + beta2*s_K*B_q[m] + c_val*t0_K*Q_vec[m]) for m in range(10)]
        gK = [r_K*B_q[m] + s_K*A_q[m] for m in range(10)]      # (Theta - Theta_bar)/(2v): anula-se em d_K
        out[eps] = dict(beta2=beta2, A_q=A_q, B_q=B_q, c_val=c_val, r=r_K, s=s_K, t0=t0_K, fK=fK, gK=gK, Xr=Xr)
    return K_bnf, w_K, out


def _unit(k, n=10):
    return [pari(1 if j == k else 0) for j in range(n)]


def feixe_theta(data, o):
    """Reembute D_2 sobre K pelo sistema linear |d_K| (classe H_4 + T_theta):
    V = {quadricas q mod I(D_2) que se anulam em d_K} (dim 4), e o feixe de quadricas
    {sum c_ij m_i m_j = 0} satisfeito por m_i = q_i/sqrt(f_K). Devolve (qs, S0, S1)."""
    f2_q, g2_q = data["f2_q"], data["g2_q"]
    fK, gK = o["fK"], o["gK"]
    # (1) q*gK - q'*fK - a*F2 - b*G2 = 0
    cols = [mul_qvec(_unit(k), gK) for k in range(10)]
    cols += [[-x for x in mul_qvec(_unit(k), fK)] for k in range(10)]
    cols += [[-x for x in mul_qvec(_unit(k), f2_q)] for k in range(10)]
    cols += [[-x for x in mul_qvec(_unit(k), g2_q)] for k in range(10)]
    M = pari.matrix(35, 40, [cols[c][r] for r in range(35) for c in range(40)])
    ker = pari.matker(M)
    # projeta em q e reduz modulo <F2, G2>
    piv = None
    for i in range(10):
        for j in range(i+1, 10):
            d = f2_q[i]*g2_q[j] - f2_q[j]*g2_q[i]
            if d != 0:
                piv = (i, j, d); break
        if piv: break
    i0, j0, d0 = piv
    def red(q):
        lf = (q[i0]*g2_q[j0] - q[j0]*g2_q[i0]) / d0
        lg = (f2_q[i0]*q[j0] - f2_q[j0]*q[i0]) / d0
        return [q[m] - lf*f2_q[m] - lg*g2_q[m] for m in range(10)]
    qs_all = [red([ker[c][r] for r in range(10)]) for c in range(len(ker))]
    Mq = pari.matrix(10, len(qs_all), [qs_all[c][r] for r in range(10) for c in range(len(qs_all))])
    im = pari.matimage(Mq)
    qs = [[im[c][r] for r in range(10)] for c in range(len(im))]
    assert len(qs) == 4, f"dim V_theta = {len(qs)} (esperado 4); nucleo {len(ker)}"
    polK = fK[0].mod()
    qs = reduz_base_K(qs, polK)
    # (2) sum_{i<=j} c_ij q_i q_j - a*F2 - b*G2 = 0
    pares = [(i, j) for i in range(4) for j in range(i, 4)]
    cols = [mul_qvec(qs[i], qs[j]) for (i, j) in pares]
    cols += [[-x for x in mul_qvec(_unit(k), f2_q)] for k in range(10)]
    cols += [[-x for x in mul_qvec(_unit(k), g2_q)] for k in range(10)]
    M = pari.matrix(35, 30, [cols[c][r] for r in range(35) for c in range(30)])
    ker = pari.matker(M)
    Mc = pari.matrix(10, len(ker), [ker[c][r] for r in range(10) for c in range(len(ker))])
    im = pari.matimage(Mc)
    assert len(im) == 2, f"feixe com dimensao {len(im)} (esperado 2)"
    im = reduz_base_K([[im[c][r] for r in range(10)] for c in range(2)], polK)
    Ss = []
    for c in range(2):
        S = [[pari(0)]*4 for _ in range(4)]
        for idx, (i, j) in enumerate(pares):
            v = im[c][idx]
            if i == j: S[i][i] = v
            else: S[i][j] = S[j][i] = v/2
        Ss.append(S)
    return qs, Ss[0], Ss[1]


def quartica_IJ(F):
    a, b, c, d, e = [pari.polcoef(F, 4-k) for k in range(5)]
    I = 12*a*e - 3*b*d + c*c
    J = 72*a*c*e - 27*a*d*d - 27*b*b*e + 9*b*c*d - 2*c*c*c
    return I, J


if __name__ == "__main__":
    from d2_reduzido import build_D2_reduzido
    pari.allocatemem(512*10**6, 4*10**9, silent=True)
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 4273
    q = p - 2
    t = time.time()
    data = build_D2_reduzido(p)
    K_bnf, w_K, out = nivel_K(data)
    mx = lambda v: max(digitos(x) for x in v)
    jE = pari.ellinit([0, 2*(p+2), 0, q*q, 0]).j()
    for eps in (1, -1):
        o = out[eps]
        print(f"eps={eps:+d}: digitos X {digitos(o['Xr'])}, t0 {digitos(o['t0'])}, f_K {mx(o['fK'])}", flush=True)
        t1 = time.time()
        qs, S0, S1 = feixe_theta(data, o)
        Xv = pari("X")
        F = pari.matdet(pari.matrix(4, 4, [S0[r][c]*Xv + S1[r][c] for r in range(4) for c in range(4)]))
        I, J = quartica_IJ(F)
        jF = 1728*4*I**3/(4*I**3 - J**2)
        print(f"   feixe theta: {time.time()-t1:.1f}s; digitos q_i {max(mx(qq) for qq in qs)}, S {max(mx(r) for S in (S0,S1) for r in S)}, F {digitos(F)};  j(F) == j(E'): {pari.lift(jF) == jE}", flush=True)
    print("tempo total", round(time.time()-t, 1))
