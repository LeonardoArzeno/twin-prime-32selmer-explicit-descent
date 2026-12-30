"""conica_biquad.py -- resolve c1 u1^2 + c2 u2^2 + c3 u3^2 = 0 sobre Omega' (grau 8) SEM corpo de grau 16.

Se D = -c_j/c_i e' fixo modulo quadrados por uma involucao sigma de Omega' (com N(r) = +1), entao
D = D0 * T^2 com D0 no corpo fixo F (grau 4), e  L = Omega'(sqrt D) = F(sqrt delta, sqrt D0)  e' biquadratico
sobre F, com subcorpos de grau 8:  K1 = Omega', K2 = F(sqrt D0), K3 = F(sqrt(delta D0)).

Elementos de L sao pares (za, zb) = za + zb*sqrt(D0), za, zb em Omega'.  Norma para Omega': za^2 - D0 zb^2.
As S-unidades de L vem de K1, K2, K3 mais raizes quadradas ("de Kuroda") de produtos g1 g2 g3 que sao
quadrados em L -- achadas por algebra linear sobre F_2 com caracteres quadraticos em primos de grau 1 de L.
So' bnfinit de grau <= 8.  A solucao final e' conferida por igualdade exata."""
import os, sys, time
from cypari import pari
from nf_util import alg, reduz_mod_quadrados, tam, tira_quadrado_ideal, reduz_por_unidades
from norma_mod2 import raiz_em, _gens_classe
from raiz_real import raiz_real


# ------------------------------------------------------------------ F_2
def relacoes_F2(vecs):
    piv, ker = {}, []
    for i, v in enumerate(vecs):
        tag = 1 << i
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h][0]; tag ^= piv[h][1]
            else:
                piv[h] = (v, tag); break
        if v == 0:
            ker.append(tag)
    return ker, piv


def resolve_F2(piv, alvo):
    tag = 0
    v = alvo
    while v:
        h = v.bit_length() - 1
        if h not in piv:
            return None
        v ^= piv[h][0]; tag ^= piv[h][1]
    return tag


def bits(tag):
    out, i = [], 0
    while tag:
        if tag & 1: out.append(i)
        tag >>= 1; i += 1
    return out


# ------------------------------------------------------------------ avaliacao mod ell
class Red:
    """Elemento de Omega' (Mod em b) preparado para reducao modulo primos de grau 1."""
    __slots__ = ("nums", "den")
    def __init__(self, z, n=8):
        l = pari.lift(z)
        cs = [pari.polcoef(l, i) for i in range(n)]
        den = 1
        for c in cs: den = int(pari.lcm(den, pari.denominator(c)))
        self.nums = [int(c*den) for c in cs]
        self.den = den
    def val(self, pots, ell):
        d = self.den % ell
        if d == 0: raise ZeroDivisionError
        s = 0
        for c, pw in zip(self.nums, pots):
            s += (c % ell)*pw
        return (s % ell)*pow(d, -1, ell) % ell


def primos_split(P8, quantos, evitar, inicio):
    """Primos racionais que se decompoem totalmente em Omega', com as 8 raizes de P8."""
    out = []
    ell = inicio
    var = str(pari.variable(P8))
    Px = pari.subst(P8, var, "x")
    while len(out) < quantos:
        ell = int(pari.nextprime(ell + 1))
        if ell in evitar: continue
        try:
            rts = pari.polrootsmod(Px, ell)
        except Exception:
            continue
        if len(rts) == 8:
            out.append((ell, [int(pari.lift(r)) for r in rts]))
    return out


def sqrt_mod(a, ell):
    r = pari.Mod(a, ell)
    if not bool(r.issquare()): return None
    return int(pari.lift(pari.sqrt(r)))


# ------------------------------------------------------------------ corpos
def involucoes(Om, P8):
    var = str(pari.variable(P8))
    bO = pari.Mod(pari(var), P8)
    out = []
    for g in pari.nfgaloisconj(Om):
        g = pari.Mod(pari.lift(g), P8)
        if g == bO: continue
        if pari.subst(pari.lift(g), var, g) == bO:
            out.append(g)
    return out


def ap(sig, z, P8):
    var = str(pari.variable(P8))
    return pari.Mod(1, P8)*pari.subst(pari.lift(z), var, sig)


def desce(Om, P8, x, sig):
    """Se sigma(x)/x = r^2 com N(r) = +1: devolve (x0, t) com x = x0 t^2 e sigma(x0) = x0. Senao None."""
    var = str(pari.variable(P8))
    bO = pari.Mod(pari(var), P8)
    r = raiz_em(Om, ap(sig, x, P8)/x)
    if r is None: return None
    if r*ap(sig, r, P8) != 1: return None
    for c in (pari.Mod(1, P8), bO, bO + 1, bO*bO, bO*bO + 1, bO*bO*bO):
        t = c + ap(sig, c, P8)/r
        if t != 0:
            x0 = x/(t*t)
            assert ap(sig, x0, P8) == x0
            return x0, t
    return None


def corpo_fixo(Om, P8, sig):
    """F = (Omega')^sigma: devolve dict(bnf, pol (variavel a), aO = imagem de a em Omega', inv)."""
    var = str(pari.variable(P8))
    bO = pari.Mod(pari(var), P8)
    for c in (bO, bO*bO, bO*bO + bO, bO*bO*bO, bO*bO*bO + bO):
        phi = c + ap(sig, c, P8)
        mp = pari.minpoly(phi)
        if int(pari.poldegree(mp)) == 4: break
    else:
        raise RuntimeError("sem gerador do corpo fixo")
    pr = pari.polredbest(mp, 1)
    gF = pr[0]
    rev = pari.modreverse(pr[1])
    aO = pari.Mod(1, P8)*pari.subst(pari.lift(rev), "x", phi)
    assert pari.subst(gF, "x", aO) == 0
    gFa = pari.subst(gF, "x", "a")
    bnfF = pari.bnfinit(gFa, 1)
    MF = pari.matrix(8, 4, [pari.polcoef(pari.lift(aO**i), r) for r in range(8) for i in range(4)])
    def iota(c):
        return pari.Mod(1, P8)*pari.subst(pari.lift(c), "a", aO)
    def inv(z):
        co = pari.matinverseimage(MF, pari.Col([pari.polcoef(pari.lift(z), r) for r in range(8)]))
        assert len(co) == 4, "elemento fora do corpo fixo"
        return pari.Mod(sum(co[i]*pari("a")**i for i in range(4)), gFa)
    return dict(bnf=bnfF, pol=gFa, aO=aO, iota=iota, inv=inv)


def extensao(F, d, verbose=True, nome="K"):
    """K = F(sqrt d), corpo absoluto de grau 8 com bnfinit(,1). par(z) = (e0, e1) em F^2, z = e0 + e1 sqrt d."""
    t0 = time.time()
    bnfF, gFa = F["bnf"], F["pol"]
    eq = pari.rnfequation(bnfF, pari("x^2") - pari.lift(d), 1)
    Praw, a_abs, k = eq[0], eq[1], int(eq[2])
    pr = pari.polredbest(Praw, 1)
    P, gen = pr[0], pr[1]
    a_in = pari.subst(pari.lift(a_abs), "x", gen)
    s_in = gen - k*a_in
    assert s_in*s_in == pari.subst(pari.lift(d), "a", a_in)
    bnf = pari.bnfinit(P, 1)
    base = [a_in**i for i in range(4)] + [s_in*a_in**i for i in range(4)]
    B = pari.matrix(8, 8, [pari.polcoef(pari.lift(base[c]), r) for r in range(8) for c in range(8)])
    Binv = B**(-1)
    aF = pari.Mod(pari("a"), gFa)
    def par(z):
        lv = pari.lift(alg(bnf, z))
        co = Binv*pari.Col([pari.polcoef(lv, r) for r in range(8)])
        return sum(co[i]*aF**i for i in range(4)) + pari.Mod(0, gFa), sum(co[4+i]*aF**i for i in range(4)) + pari.Mod(0, gFa)
    if verbose:
        print(f"   [{nome} = {P}: bnfinit(,1) em {time.time()-t0:.1f}s; disc {pari.factor(abs(bnf[6][2]))}; "
              f"assinatura {bnf[6][1]}; clgp {bnf[7][0][1]}; reg {float(bnf[7][1]):.3g}]", flush=True)
    return dict(bnf=bnf, P=P, par=par)


def s_unidades(bnf, primos):
    """Geradores de U_S / U_S^2 em forma fatorada: (bases explicitas, lista de conjuntos de indices de expoente impar)."""
    S = []
    for ell in sorted(primos): S += list(pari.idealprimedec(bnf, ell))
    U = pari.bnfunits(bnf, S)
    bases, idx, linhas = [], {}, []
    def indice(el):
        key = str(el)
        if key not in idx:
            idx[key] = len(bases); bases.append(alg(bnf, el))
        return idx[key]
    expo = []
    for g in U[0]:
        ex = {}
        if str(pari.type(g)) == "t_MAT":
            for k in range(len(g[0])):
                i_ = indice(g[0][k])
                ex[i_] = ex.get(i_, 0) + int(g[1][k])
        else:
            i_ = indice(g)
            ex[i_] = ex.get(i_, 0) + 1
        linhas.append({i_ for i_, e_ in ex.items() if e_ % 2})
        expo.append(ex)
    return bases, linhas, S, expo


def tira2(bnf, y):
    """Como tira_quadrado_ideal, mas devolve tambem o multiplicador: (y', tau) com y' = y * tau^2."""
    n = int(pari.poldegree(bnf[6][0]))
    um = pari.Mod(1, bnf[6][0])
    fac = pari.idealfactor(bnf, y)
    I = pari.matid(n)
    algum = False
    for k in range(len(fac[0])):
        e = int(fac[1][k])
        h = e // 2 if e >= 0 else -((-e) // 2)
        if h:
            I = pari.idealmul(bnf, I, pari.idealpow(bnf, fac[0][k], h)); algum = True
    if not algum:
        return y, um
    red = pari.idealred(bnf, [pari.idealinv(bnf, I), pari(1)])
    t = alg(bnf, red[1])
    def altura_norma(z):
        N = pari.norm(z[0])
        return abs(int(pari.numerator(N))) * abs(int(pari.denominator(N)))
    return min([(y*t*t, t), (y/(t*t), 1/t), (y, um)], key=altura_norma)


def produto(bnf, bases, conj):
    y = pari.Mod(1, bnf[6][0])
    for i in sorted(conj):
        y = y*bases[i]
    return y


def reduz_prod(bnf, bases, conj, usa_unidades=True):
    """Produto dos bases[i], i em conj, reduzido modulo quadrados do corpo (ideal + unidades)."""
    y = pari.Mod(1, bnf[6][0])
    for i in sorted(conj):
        y = y*bases[i]
    if len(conj) == 0:
        return y
    y = tira_quadrado_ideal(bnf, y)
    if usa_unidades:
        try:
            for _ in range(4):
                y2, ex = reduz_por_unidades(bnf, y, 2)
                if all(e == 0 for e in ex) or tam(bnf, y2) >= tam(bnf, y): break
                y = y2
        except Exception as exc:
            print(f"   [aviso: reducao por unidades falhou: {str(exc)[:80]}]", flush=True)
    return y


# ------------------------------------------------------------------ nucleo
def resolve_conica_biquad(Om, P8, c1, c2, c3, primos_Q, rotulo, pasta, verbose=True, primos_extra=(3, 5, 7, 11, 13)):
    var = str(pari.variable(P8))
    arq = os.path.join(pasta, f"conica_{rotulo}.txt")
    if os.path.exists(arq):
        u = [pari.Mod(pari(s), P8) for s in open(arq).read().split("\n")[:3]]
        if c1*u[0]*u[0] + c2*u[1]*u[1] + c3*u[2]*u[2] == 0:
            if verbose: print(f"   [conica {rotulo}: solucao lida do arquivo e conferida]", flush=True)
            return u
    T0 = time.time()
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    cs = [c1, c2, c3]
    # ---- papeis: D = -c_j/c_i desce a um corpo fixo de grau 4
    escolha = None
    for sig in involucoes(Om, P8):
        for (i, j, k) in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            D = -cs[j]/cs[i]
            Dr = reduz_mod_quadrados(Om, D)[0]
            ds = desce(Om, P8, Dr, sig)
            if ds is not None:
                escolha = (sig, (i, j, k), D, ds[0]); break
        if escolha: break
    assert escolha is not None, "nenhum quociente dos coeficientes desce a um subcorpo de grau 4"
    sig, (i, j, k), D, D0O = escolha
    E = -cs[k]/cs[i]
    F = corpo_fixo(Om, P8, sig)
    bnfF, iota, inv = F["bnf"], F["iota"], F["inv"]
    D0 = reduz_mod_quadrados(bnfF, inv(D0O))[0]
    D0o = iota(D0)
    T = raiz_em(Om, D/D0o)
    assert T is not None and D0o*T*T == D
    Er, Eq = reduz_mod_quadrados(Om, E)
    sE = raiz_em(Om, Eq)
    assert sE is not None and Er*sE*sE == E
    bO = pari.Mod(pari(var), P8)
    zd = bO - ap(sig, bO, P8)
    delta = inv(zd*zd)
    d3 = reduz_mod_quadrados(bnfF, delta*D0)[0]
    sd3 = raiz_em(Om, iota(d3)/D0o)
    assert sd3 is not None
    log(f"   [conica {rotulo}: papeis (i,j,k) = {(i, j, k)}; F = {F['pol']} (clgp {bnfF[7][0][1]}); D0 = {pari.lift(D0)}; "
        f"sinais de D0 {[int(s) for s in pari.nfeltsign(bnfF, D0)]}; tamanho de Er {tam(Om, Er)}]")
    K2 = extensao(F, D0, verbose, "K2")
    K3 = extensao(F, d3, verbose, "K3")
    one, zero = pari.Mod(1, P8), pari.Mod(0, P8)
    def par2(z):
        e0, e1 = K2["par"](z); return (iota(e0), iota(e1))
    def par3(z):
        e0, e1 = K3["par"](z); return (iota(e0), iota(e1)*sd3)
    def par1(z):
        return (z, zero)
    def mul(x, y):
        return (x[0]*y[0] + D0o*x[1]*y[1], x[0]*y[1] + x[1]*y[0])
    def nrm(x):
        return x[0]*x[0] - D0o*x[1]*x[1]
    def inv_par(x):
        n = nrm(x); return (x[0]/n, -x[1]/n)
    campos = [(Om, par1), (K2["bnf"], par2), (K3["bnf"], par3)]
    if os.environ.get("BQ_SEM_EXTRAS"): primos_extra = ()
    primos = set(primos_Q) | set(primos_extra)
    for bnf_ in (Om, K2["bnf"], K3["bnf"], bnfF):
        primos |= _gens_classe(bnf_)
    tentativa = 0
    while True:
        tentativa += 1
        t1 = time.time()
        dados = []            # por corpo: (bases, linhas, S, pares das bases)
        for (bnf_, par_) in campos:
            t3 = time.time()
            bases, linhas, S, expo = s_unidades(bnf_, primos)
            log(f"      [S-unidades de um corpo: {len(S)} primos, {len(linhas)} geradores, {time.time()-t3:.0f}s]")
            dados.append((bases, linhas, S, [par_(b_) for b_ in bases], expo))
        log(f"   [S = {sorted(primos)}: geradores {[len(d[1]) for d in dados]}, elementos de base {[len(d[0]) for d in dados]}; {time.time()-t1:.1f}s]")
        # ---- caracteres em L e em Omega'
        nG = sum(len(d[1]) for d in dados)
        nB = sum(len(d[0]) for d in dados)
        redD0 = Red(D0o)
        reds = [[(Red(pa[0]), Red(pa[1])) for pa in d[3]] for d in dados]
        redN = [[Red(nrm(pa)) for pa in d[3]] for d in dados[1:]]      # normas das bases de K2, K3
        chL = [[0]*len(d[0]) for d in dados]       # bitmask de caracteres de L por elemento de base
        chO = [[0]*len(d[0]) for d in dados[1:]]   # bitmask de caracteres de Omega' da norma, bases de K2 e K3
        listaL, listaO = [], []                    # (ell, rho, r) e (ell, rho)
        precisaL, precisaO = nG + 60, nG + 2*len(dados[0][1]) + 160
        ell0 = 10**6
        while len(listaL) < precisaL or len(listaO) < precisaO:
            for (ell, rts) in primos_split(P8, 4, primos, ell0):
                ell0 = ell
                for rho in rts:
                    pots = [pow(rho, e, ell) for e in range(8)]
                    try:
                        d0 = redD0.val(pots, ell)
                        vals = [[(ra.val(pots, ell), rb.val(pots, ell)) for (ra, rb) in rr] for rr in reds]
                        vn = [[rn.val(pots, ell) for rn in rr] for rr in redN]
                    except ZeroDivisionError:
                        continue
                    if all(x != 0 for rr in vn for x in rr) and len(listaO) < precisaO + 40:
                        bit = 1 << len(listaO)
                        for f_ in range(2):
                            for b_, x in enumerate(vn[f_]):
                                if pow(x, (ell-1)//2, ell) != 1: chO[f_][b_] |= bit
                        listaO.append((ell, rho))
                    r = sqrt_mod(d0, ell) if d0 else None
                    if r is None or len(listaL) >= precisaL + 40: continue
                    for rr_ in (r, ell - r):
                        ev = [[(va + rr_*vb) % ell for (va, vb) in rr] for rr in vals]
                        if any(x == 0 for rr in ev for x in rr): continue
                        bit = 1 << len(listaL)
                        for f_ in range(3):
                            for b_, x in enumerate(ev[f_]):
                                if pow(x, (ell-1)//2, ell) != 1: chL[f_][b_] |= bit
                        listaL.append((ell, rho, rr_))
        # vetores dos geradores
        gens = []      # (corpo, indice do gerador)
        vL = []
        for f_ in range(3):
            for g_, lin in enumerate(dados[f_][1]):
                v = 0
                for b_ in lin: v ^= chL[f_][b_]
                gens.append((f_, g_)); vL.append(v)
        ker, _ = relacoes_F2(vL)
        # ---- parte trivial do nucleo: vem das S-unidades de F (vistas em dois dos tres corpos) e dos nucleos de um corpo so'
        def char_L(pa):
            ra, rb = Red(pa[0]), Red(pa[1]); v = 0
            for n_, (ell, rho, r_) in enumerate(listaL):
                pots = [pow(rho, e, ell) for e in range(8)]
                val = (ra.val(pots, ell) + r_*rb.val(pots, ell)) % ell
                if val == 0: raise ZeroDivisionError
                if pow(val, (ell-1)//2, ell) != 1: v |= 1 << n_
            return v
        desloc = [0, len(dados[0][1]), len(dados[0][1]) + len(dados[1][1])]
        pivs, triviais = [], []
        for f_ in range(3):
            n_f = len(dados[f_][1])
            kf, pf = relacoes_F2(vL[desloc[f_]:desloc[f_] + n_f])
            pivs.append(pf)
            triviais += [tg << desloc[f_] for tg in kf]
        basesF, linhasF, _SF, _exF = s_unidades(bnfF, primos)
        nF_ok = 0
        for lin in linhasF:
            fe = pari.Mod(1, F["pol"])
            for b_ in sorted(lin): fe = fe*basesF[b_]
            try:
                cf = char_L((iota(fe), zero))
            except ZeroDivisionError:
                continue
            tg = [resolve_F2(pivs[f_], cf) for f_ in range(3)]
            if any(x is None for x in tg): continue
            nF_ok += 1
            triviais.append((tg[0] << desloc[0]) ^ (tg[1] << desloc[1]))
            triviais.append((tg[0] << desloc[0]) ^ (tg[2] << desloc[2]))
        _, pt = relacoes_F2(triviais)
        pt = {h: v for h, (v, _) in pt.items()}
        nao_triviais = []
        for tg in ker:
            v = tg
            while v:
                h = v.bit_length() - 1
                if h in pt: v ^= pt[h]
                else:
                    pt[h] = v; nao_triviais.append(v); break
        log(f"   [{len(listaL)} caracteres de L, {len(listaO)} de Omega'; nucleo (produtos que sao quadrados em L): dimensao {len(ker)}; "
            f"S-unidades de F: {len(linhasF)} ({nF_ok} usadas); parte nao trivial: dimensao {len(nao_triviais)}; {time.time()-t1:.1f}s]")
        ker = nao_triviais

        def char_O(x):
            rx = Red(x); v = 0
            for n_, (ell, rho) in enumerate(listaO):
                pots = [pow(rho, e, ell) for e in range(8)]
                val = rx.val(pots, ell)
                if val == 0: raise ZeroDivisionError
                if pow(val, (ell-1)//2, ell) != 1: v |= 1 << n_
            return v

        tempos_raiz = []
        def raiz_de(tag):
            """Raiz quadrada em L do produto dos geradores em tag, corrigida para o produto GENUINO de S-unidades:
            G_f = prod_b b^{N_b} (S-unidade de K_f) = y0 * m^2, y0 = prod b^{N_b mod 2}, m = prod b^{floor(N_b/2)};
            h_f = y0 * tau^2 (reduzido); raiz genuina = sqrt(h_1 h_2 h_3) * prod_{f=2,3} (m_f / tau_f), e so' importa
            a classe de m_f/tau_f modulo quadrados de K_f:  kappa_f = prod b^{floor(N_b/2) mod 2} * tau_f (reduzido)."""
            Ntot = [dict(), dict(), dict()]
            for n_ in bits(tag):
                f_, g_ = gens[n_]
                for b_, e_ in dados[f_][4][g_].items():
                    Ntot[f_][b_] = Ntot[f_].get(b_, 0) + e_
            hs, y, kap = [], (one, zero), []
            tp = [time.time()]
            for f_ in range(3):
                bnf_, par_ = campos[f_]
                impares = {b_ for b_, e_ in Ntot[f_].items() if e_ % 2}
                h, tau = tira2(bnf_, produto(bnf_, dados[f_][0], impares))
                hs.append(h); y = mul(y, par_(h))
                if f_ > 0:
                    mm = {b_ for b_, e_ in Ntot[f_].items() if (e_ // 2) % 2}
                    kap.append(par_(tira2(bnf_, produto(bnf_, dados[f_][0], mm)*tau)[0]))
                tp.append(time.time())
            ya, yb = y
            n = raiz_real(Om, P8, ya*ya - D0o*yb*yb)
            if n is None: return None
            z = None
            for sg in (1, -1):
                c = (ya + sg*n)/2
                if c == 0: continue
                u1 = raiz_real(Om, P8, c)
                if u1 is not None:
                    z = (u1, yb/(2*u1)); break
            if z is None and yb == 0:
                u2 = raiz_real(Om, P8, ya/D0o)
                if u2 is not None: z = (zero, u2)
            if z is None: return None
            assert mul(z, z) == (ya, yb)
            tp.append(time.time())
            z = mul(mul(z, kap[0]), kap[1])
            tempos_raiz.append([round(tp[i_+1] - tp[i_], 1) for i_ in range(len(tp) - 1)] + [[len(c_) for c_ in Ntot], [tam(campos[f_][0], hs[f_]) for f_ in range(3)]])
            return z

        t1 = time.time()
        raizes = []
        for n_tag, tag in enumerate(ker):
            t2 = time.time()
            z = raiz_de(tag)
            if z is None:
                log("   [aviso: vetor do nucleo cujo produto nao e' quadrado em L (caracteres insuficientes)]")
                continue
            raizes.append((tag, z, nrm(z)))
            log(f"      raiz {n_tag+1}/{len(ker)}: {len(bits(tag))} geradores, tamanho {max(tam(Om, z[0]), tam(Om, z[1]))}, {time.time()-t2:.1f}s; "
                f"[tempos K1, K2, K3, raizes; no. de bases; tamanhos h] = {tempos_raiz[-1] if tempos_raiz else ''}")
        log(f"   [{len(raizes)} raizes de Kuroda explicitas; tamanho maximo {max([max(tam(Om, z[0]), tam(Om, z[1])) for _, z, _ in raizes] + [0])}; {time.time()-t1:.1f}s]")
        # ---- sistema final: norma == Er modulo quadrados de Omega'
        try:
            alvo = char_O(Er)
            vR = [char_O(n_) for (_, _, n_) in raizes]
        except ZeroDivisionError:
            primos |= {3 + 2*tentativa}; continue
        cols, quem = [], []
        for f_ in (1, 2):
            for g_, lin in enumerate(dados[f_][1]):
                v = 0
                for b_ in lin: v ^= chO[f_-1][b_]
                cols.append(v); quem.append(("g", f_, g_))
        for n_, v in enumerate(vR):
            cols.append(v); quem.append(("r", n_))
        _, piv = relacoes_F2(cols)
        sol = resolve_F2(piv, alvo)
        if sol is None:
            novos = [x for x in (17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61) if x not in primos][:3]
            log(f"   [sem solucao com este S; acrescento {novos}]")
            assert novos and tentativa < 5, "equacao de norma sem solucao"
            primos |= set(novos); continue
        usados = [quem[n_] for n_ in bits(sol)]
        ur = [q_[1] for q_ in usados if q_[0] == "r"]
        log(f"   [solucao mod 2: {len(usados)} geradores, dos quais {len(ur)} raizes de Kuroda]")
        # ---- segunda rodada: uma unica raiz combinada + S-unidades de K2, K3
        zc = (one, zero)
        if ur:
            tagc = 0
            for n_ in ur: tagc ^= raizes[n_][0]
            if len(ur) == 1:
                zc = raizes[ur[0]][1]
            else:
                zc = raiz_de(tagc)
                assert zc is not None
        cols2 = cols[:len(cols) - len(vR)]
        _, piv2 = relacoes_F2(cols2)
        sol2 = resolve_F2(piv2, alvo ^ char_O(nrm(zc)))
        if sol2 is None:
            log("   [segunda rodada sem solucao; uso o produto da primeira]")
            z = (one, zero)
            for n_ in ur: z = mul(z, raizes[n_][1])
            sel = [quem[n_] for n_ in bits(sol) if quem[n_][0] == "g"]
        else:
            z = zc
            sel = [quem[n_] for n_ in bits(sol2)]
        for f_ in (1, 2):
            conj = set()
            for q_ in sel:
                if q_[1] == f_: conj ^= dados[f_][1][q_[2]]
            bnf_, par_ = campos[f_]
            z = mul(z, par_(reduz_prod(bnf_, dados[f_][0], conj)))
        s = raiz_real(Om, P8, nrm(z)/Er)
        if s is None:
            log("   [N(z)/E nao e' quadrado: caracteres insuficientes; repito com mais primos]")
            assert tentativa < 5
            primos |= {x for x in (17, 19, 23) if x not in primos}; continue
        break
    u = [None, None, None]
    u[i], u[j], u[k] = z[0], z[1]/T, s/sE
    assert c1*u[0]*u[0] + c2*u[1]*u[1] + c3*u[2]*u[2] == 0
    open(arq, "w").write("\n".join(str(pari.lift(x)) for x in u) + "\n" + str(P8) + "\n")
    log(f"   [conica {rotulo}: RESOLVIDA (biquadratico, so' grau <= 8) e conferida em {time.time()-T0:.0f}s; tamanho da solucao {max(tam(Om, x) for x in u)}]")
    return u


if __name__ == "__main__":
    PASTA = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, PASTA)
    sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
    sys.set_int_max_str_digits(0)
    pari.allocatemem(1024*10**6, int(os.environ.get("PARI_MAX_GB", "8"))*10**9, silent=True)
    from run_32selmer import nivel_K, feixe_theta
    from d2_reduzido import build_D2_reduzido
    from cones import estrutura_cones
    from emparelha import eps_theta
    p = int(sys.argv[1]); j = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    suf = sys.argv[3] if len(sys.argv) > 3 else ""
    data = build_D2_reduzido(p)
    K_bnf, w_K, out = nivel_K(data)
    eps = eps_theta(data, w_K)
    qs, S0, S1 = feixe_theta(data, out[eps])
    st = estrutura_cones(p, data["di"], S0, S1)
    Om = st["Om"]
    ks = [k for k in range(4) if k != j]
    k1, k2, k3 = ks
    u = resolve_conica_biquad(Om, st["P8"], st["C"][j][k1], st["C"][j][k2], st["C"][j][k3], [2, p, p-2],
                              f"{p}_{'p' if eps > 0 else 'm'}_{j}_{k1}{k2}{k3}_bq{suf}", PASTA)
