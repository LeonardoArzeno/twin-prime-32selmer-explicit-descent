"""build_D2_reduzido(p): mesmo D_2 de stamminger_C8.build_D2_and_ell1, mas com o ponto da conica
sobre M_2 reduzido modulo quadrados de L8 = M_2(sqrt(D)) (S-unidades), o que encolhe ell1, Q, c_Q."""
import sys, time
sys.path.insert(0, r"C:\Users\Leo\Desktop\rieman\selmer_16_32_2026-12-27")
sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
from cypari import pari
import stamminger_C8, solve_gamma1_fast
from nf_util import reduz_mod_quadrados, digitos

_orig = solve_gamma1_fast.solve_norm_L8_M2
INFO = {}


def _solve_reduzido(M2_bnf, D_red, E_cone, bach_bound=0.01):
    x, y, w = _orig(M2_bnf, D_red, E_cone, bach_bound=bach_bound)
    t0 = time.time()
    pol_M2 = M2_bnf[6][0]
    abs_eq = pari.rnfequation(M2_bnf, pari("x^2") - pari.lift(D_red), 1)
    pol8_raw, y_in_raw, k_shift = abs_eq[0], abs_eq[1], int(abs_eq[2])
    pr = pari.polredbest(pol8_raw, 1)
    pol8, gen = pr[0], pr[1]
    y8 = pari.subst(pari.lift(y_in_raw), pari("x"), gen)
    sD = gen - k_shift*y8
    old_prec = pari.default("realprecision")
    pari.default("realprecision", 150)
    L8 = pari.bnfinit(pol8, 1, [pari(str(bach_bound)), pari(str(bach_bound)), pari(4)])
    to8 = lambda el: pari.subst(pari.lift(el), pari("y"), y8)
    basis = [y8**j for j in range(4)] + [sD*(y8**j) for j in range(4)]
    B = pari.matrix(8, 8, [pari.polcoef(pari.lift(basis[c]), r) for r in range(8) for c in range(8)])
    Binv = B**(-1)
    ymod = pari.Mod(pari("y"), pol_M2)
    def pair(el8):
        lv = pari.lift(el8)
        co = Binv*pari.Col([pari.polcoef(lv, r) for r in range(8)])
        return sum(co[j]*ymod**j for j in range(4)), sum(co[4+j]*ymod**j for j in range(4))
    Z = to8(x) + to8(y)*sD
    Zr, _ = reduz_mod_quadrados(L8, Z)
    x2, y2 = pair(Zr)
    w2sq = (x2*x2 - D_red*y2*y2)/E_cone
    rts = pari.nfroots(M2_bnf, pari("x^2") - pari.lift(w2sq))
    assert len(rts) >= 1, "N(Z reduzido)/E nao e quadrado em M_2"
    w2 = pari.Mod(pari.lift(rts[0]), pol_M2)
    assert x2*x2 - D_red*y2*y2 == E_cone*w2*w2
    pari.default("realprecision", old_prec)
    INFO["digitos"] = (max(digitos(x), digitos(y), digitos(w)), max(digitos(x2), digitos(y2), digitos(w2)))
    INFO["L8_pol"] = str(pol8)
    print(f"  [ponto da conica sobre M_2: {INFO['digitos'][0]} -> {INFO['digitos'][1]} digitos, {time.time()-t0:.1f}s]", flush=True)
    return x2, y2, w2


def build_D2_reduzido(p, bach_bound=0.01):
    stamminger_C8.solve_norm_L8_M2 = _solve_reduzido
    try:
        return stamminger_C8.build_D2_and_ell1(p, bach_bound=bach_bound)
    finally:
        stamminger_C8.solve_norm_L8_M2 = _orig


if __name__ == "__main__":
    sys.set_int_max_str_digits(0)
    pari.allocatemem(256*10**6, 2*10**9, silent=True)
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 4273
    data = build_D2_reduzido(p)
    mx = lambda v: max(digitos(x) for x in v)
    print("digitos: ell1", mx(data["ell1"]), " Q_vec", mx(data["Q_vec"]), " c_Q", digitos(data["c_Q"]), " c_Q =", data["c_Q"])
    print("ell1 =", [pari.lift(e) for e in data["ell1"]])
