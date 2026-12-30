"""Corpo Omega' = Q(sqrt2, sqrtp, sqrt(w(dr+w))), diagonalizacao do feixe theta e conicas dos cones."""
import sys, time
from cypari import pari
from nf_util import alg, reduz_mod_quadrados, tam


def corpo_Omega(p, di):
    comp = pari.polcompositum(pari(f"x^4 - {4*p}*x^2 + {2*p*di*di}"), pari("x^2-2"))
    assert len(comp) == 1 and int(pari.poldegree(comp[0])) == 8
    P8 = pari.polredbest(comp[0]).subst("x", "b")
    return pari.bnfinit(P8, 1), P8


def estrutura_cones(p, di, S0, S1):
    Om, P8 = corpo_Omega(p, di)
    ok = None
    for wr in pari.nfroots(Om, pari(f"x^2-{2*p}")):
        wO = pari.Mod(pari.lift(wr), P8)
        toO = lambda a_, wO=wO: pari.polcoef(pari.lift(a_), 0) + pari.polcoef(pari.lift(a_), 1)*wO
        S0o = [[toO(S0[r][c]) for c in range(4)] for r in range(4)]
        S1o = [[toO(S1[r][c]) for c in range(4)] for r in range(4)]
        F = pari.matdet(pari.matrix(4, 4, [S0o[r][c]*pari("X") + S1o[r][c] for r in range(4) for c in range(4)]))
        lams = pari.nfroots(Om, pari.lift(F))
        if len(lams) == 4:
            ok = (wO, S0o, S1o, [pari.Mod(pari.lift(l), P8) for l in lams]); break
    assert ok is not None, "F_theta nao se decompoe em Omega'"
    wO, S0o, S1o, lams = ok
    Vs, As = [], []
    for l in lams:
        G = pari.matrix(4, 4, [l*S0o[r][c] + S1o[r][c] for r in range(4) for c in range(4)])
        ker = pari.matker(G)
        assert len(ker) == 1
        v = [ker[0][r] for r in range(4)]
        Vs.append(v)
        As.append(sum(S0o[r][c]*v[r]*v[c] for r in range(4) for c in range(4)))
    # ortogonalidade dos vertices em relacao a S0 e S1 (feixe diagonal)
    for i in range(4):
        for j in range(i+1, 4):
            assert sum(S0o[r][c]*Vs[i][r]*Vs[j][c] for r in range(4) for c in range(4)) == 0
            assert sum(S1o[r][c]*Vs[i][r]*Vs[j][c] for r in range(4) for c in range(4)) == 0
    C = [[(As[k]*(lams[j] - lams[k]) if k != j else None) for k in range(4)] for j in range(4)]
    return dict(Om=Om, P8=P8, wO=wO, toO=toO, S0o=S0o, S1o=S1o, lams=lams, Vs=Vs, As=As, C=C)


if __name__ == "__main__":
    sys.path.insert(0, r"C:\Users\Leo\Desktop\rieman\selmer_16_32_2026-12-27")
    sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
    sys.set_int_max_str_digits(0)
    pari.allocatemem(512*10**6, 4*10**9, silent=True)
    from run_32selmer import nivel_K, feixe_theta
    from d2_reduzido import build_D2_reduzido
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 4273
    eps = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    data = build_D2_reduzido(p)
    K_bnf, w_K, out = nivel_K(data)
    qs, S0, S1 = feixe_theta(data, out[eps])
    t = time.time()
    st = estrutura_cones(p, data["di"], S0, S1)
    Om = st["Om"]
    print(f"Omega' ok, clgp {Om[7][0][1]}, vertices ortogonais conferidos [{time.time()-t:.1f}s]", flush=True)
    def eh_quadrado(z):
        return len(pari.nfroots(Om, pari("x^2") - pari.lift(z))) > 0
    for j in range(4):
        ks = [k for k in range(4) if k != j]
        for (k1, k2) in ((ks[0], ks[1]), (ks[0], ks[2]), (ks[1], ks[2])):
            D = -st["C"][j][k2]/st["C"][j][k1]
            Dr = reduz_mod_quadrados(Om, D)[0]
            sg = [int(x) for x in pari.nfeltsign(Om, Dr)]
            fa = pari.idealfactor(Om, Dr)
            imp = sorted({int(fa[0][i][0]) for i in range(len(fa[0])) if int(fa[1][i]) % 2})
            print(f"cone {j}, par ({k1},{k2}): D quadrado? {eh_quadrado(Dr)}; -D quadrado? {eh_quadrado(-Dr)}; no. de lugares reais negativos {sg.count(-1)}; primos com valorizacao impar {imp}; tamanho {tam(Om, Dr)}", flush=True)
