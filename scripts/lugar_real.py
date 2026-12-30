"""Contribuicao do lugar real: Omega' e' totalmente real (8 imersoes); simbolo = -1 sse valor < 0 e gamma < 0.
Tudo em reais do PARI (sem float); a precisao `bits` e' dobrada pelo chamador ate' os sinais estabilizarem."""
from cypari import pari
from run_16selmer import MONOMS2
from emparelha import L2, N_sigma


def _ev2(qv, x):
    return sum(qv[idx]*x[i]*x[j] for idx, (i, j) in enumerate(MONOMS2))


def _sg(x):
    return int(pari.sign(x))


def _pequeno(x, ref, bits):
    """|x| <= 2^(-bits/3) * max(1, |ref|)"""
    lim = pari(2)**(-(bits//3))
    a, r = pari.abs(x), pari.abs(ref)
    if r < 1: r = pari(1)
    return bool(a <= lim*r)


def pontos_reais_D2(M1, M2, bits, quantos=6):
    """Pontos reais de {x^T M1 x = x^T M2 x = 0} com x3 = 1, x2 = t."""
    out = []
    um = pari.real(pari.polroots(pari("x-1"), precision=bits)[0])
    for t in ("0", "1", "-1", "2", "-2", "3", "-3", "5", "-5", "7", "1/2", "-1/2", "10", "-10", "20", "-20", "50", "-50", "1/3", "-1/3", "100", "-100"):
        t = pari(t)
        X0, X1 = pari("X0"), pari("X1")
        vec = [X0, X1, t, pari(1)]
        f = sum(M1[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
        g = sum(M2[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
        R = pari.polresultant(f, g, "X1")
        if R == 0: continue
        for r0 in pari.polroots(R, precision=bits):
            if not _pequeno(pari.imag(r0), pari.real(r0), bits): continue
            x0 = pari.real(r0)
            fa = [pari.polcoef(pari.subst(f, "X0", x0), d, "X1") for d in (2, 1, 0)]
            ga = [pari.polcoef(pari.subst(g, "X0", x0), d, "X1") for d in (2, 1, 0)]
            den = ga[0]*fa[1] - fa[0]*ga[1]
            if _pequeno(den, ga[0]*fa[1], bits): continue
            x1 = -(ga[0]*fa[2] - fa[0]*ga[2])/den
            out.append([x0, x1, t*um, um])
            if len(out) >= quantos: return out
    return out


def simbolo_real(ctx, verbose=True, bits=400):
    data, xi, r_forms, a_xi, sinal = ctx["data"], ctx["xi"], ctx["r_forms"], ctx["a_xi"], ctx["sinal"]
    Om, P8, gam, qj, wO, wd, m, o, et = ctx["Om"], ctx["P8"], ctx["gam"], ctx["qj"], ctx["wO"], ctx["wd"], ctx["m"], ctx["o"], ctx["et"]
    dr, di = data["dr"], data["di"]
    polM2 = pari(data["pol_M2"])
    raizes = [r for r in pari.polroots(polM2, precision=bits) if _sg(pari.imag(r)) > 0]
    assert len(raizes) == 2
    ev_M2 = lambda el, s: pari.subst(pari.lift(el), "y", s)
    rhos = [pari.real(r) for r in pari.polroots(P8.subst("b", "x"), precision=bits)]
    assert len(rhos) == 8
    ev_Om = lambda z, rho: pari.subst(pari.lift(z), "b", rho)
    def ev_K(z, wR):
        l = pari.lift(z)
        return pari.polcoef(l, 0) + pari.polcoef(l, 1)*wR
    resultados = []
    for x in pontos_reais_D2(data["M1"], data["M2"], bits):
        for sgb in (1, -1):
            zs = []
            for s, sg in zip(raizes, (1, sgb)):
                c = sum(ev_M2(data["ell1"][k], s)*x[k] for k in range(4)) / ev_M2(xi, s)
                zs.append(sg*pari.sqrt(c))
            rows, rhs = [], []
            for s, z in zip(raizes, zs):
                rows.append([pari.real(s**k) for k in range(4)]); rhs.append(pari.real(z))
                rows.append([pari.imag(s**k) for k in range(4)]); rhs.append(pari.imag(z))
            y = pari.matsolve(pari.matrix(4, 4, [rows[r][c] for r in range(4) for c in range(4)]), pari.Col(rhs))
            y = [y[k] for k in range(4)]
            xr = [_ev2(r_forms[i], y) for i in range(4)]
            Qx = _ev2(data["Q_vec"], xr)
            comp = _sg(Qx)                               # C_8^+ : Q(r(y)) = a_xi N(z) > 0
            if comp != sinal: continue
            sinais_val, sinais_gam, prod = [], [], 1
            for rho in rhos:
                wR = ev_Om(wO, rho)
                L = L2(2*(dr + et*wR))
                Xn = (ev_K(wd["Xn"][0], wR), ev_K(wd["Xn"][1], wR))
                ti = (ev_K(wd["tau_inv"][0], wR), ev_K(wd["tau_inv"][1], wR))
                mR = ev_K(m, wR)
                Z13 = N_sigma(y, dr, di, L)
                W = L.add(L.mul(Xn, Z13), L.esc(mR, L.conj(Z13)))
                wv = L.mul(W, ti)
                assert _pequeno(wv[1], wv[0], bits), "parte em t de w nao nula no lugar real"
                val = sum(ev_Om(qj[idx], rho)*xr[i]*xr[jj] for idx, (i, jj) in enumerate(MONOMS2)) * wv[0]
                g = ev_Om(gam, rho)
                sv, sg_ = _sg(val), _sg(g)
                sinais_val.append(sv); sinais_gam.append(sg_)
                if sv < 0 and sg_ < 0: prod = -prod
            resultados.append((prod, sinais_val, sinais_gam))
    if verbose:
        for r in resultados[:6]:
            print(f"     ponto real ({bits} bits): simbolo {r[0]:+d}; sinais do valor {r[1]}; sinais de gamma {r[2]}", flush=True)
    return resultados


def simbolo_real_estavel(ctx, verbose=True, bits=800, max_bits=200000):
    """Dobra a precisao ate' os sinais (valor e gamma, ponto a ponto) coincidirem em duas precisoes seguidas."""
    ant = None
    while bits <= max_bits:
        try:
            atual = simbolo_real(ctx, verbose=False, bits=bits)
        except AssertionError:
            atual = None
        if atual is not None and ant is not None and atual == ant and len(atual) > 0:
            if verbose:
                for r in atual[:6]:
                    print(f"     ponto real ({bits} bits, estavel): simbolo {r[0]:+d}; sinais do valor {r[1]}; sinais de gamma {r[2]}", flush=True)
            return atual, bits
        ant = atual
        bits *= 2
    return (ant or []), bits
