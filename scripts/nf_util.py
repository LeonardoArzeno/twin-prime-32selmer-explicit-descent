"""Utilitarios de corpos de numeros (cypari) para run_32selmer.py."""
from cypari import pari


def alg(bnf, x):
    t = str(pari.type(x))
    if t == "t_COL":
        return pari.nfbasistoalg(bnf, x)
    if t in ("t_POL", "t_INT", "t_FRAC"):
        return pari.Mod(x, bnf[6][0])
    return x


def unidades(bnf):
    return [alg(bnf, f) for f in bnf[7][4]]


def log_vec(bnf, x, prec=400):
    """log|sigma(x)| nas n imersoes complexas; prec em digitos decimais."""
    bits = int(prec*3.33) + 64
    cv = pari.conjvec(alg(bnf, x), precision=bits)
    out = []
    for c in cv:
        a = pari.abs(c)
        out.append(float(pari.log(a)))
    return out


def reduz_por_unidades(bnf, x, passo=2, prec=None):
    """Multiplica x por unidades fundamentais elevadas a multiplos de `passo` para minimizar a altura.
    Devolve (x', expoentes)."""
    fu = unidades(bnf)
    if not fu:
        return x, []
    n = len(fu)
    if prec is None:
        prec = 2*digitos(x) + 200
    Lx = log_vec(bnf, x, prec)
    m = sum(Lx)/len(Lx)
    Lx = [a - m for a in Lx]
    Lu = [log_vec(bnf, f, 2*digitos(f) + 100) for f in fu]
    # minimos quadrados: min || Lx + sum a_i Lu_i ||
    G = pari.matrix(n, n, [sum(Lu[i][k]*Lu[j][k] for k in range(len(Lx))) for i in range(n) for j in range(n)])
    rhs = pari.Col([-sum(Lu[i][k]*Lx[k] for k in range(len(Lx))) for i in range(n)])
    sol = pari.matsolve(G, rhs)
    ex = [passo*int(round(float(sol[i])/passo)) for i in range(n)]
    y = x
    for e, f in zip(ex, fu):
        if e:
            y = y * f**e
    return y, ex


def digitos(x):
    return len(str(pari.lift(pari.lift(x))))


def famat_mod2(bnf, g):
    """Elemento (possivelmente em forma fatorada) reduzido modulo quadrados: expoentes mod 2."""
    if str(pari.type(g)) == "t_MAT":
        y = pari.Mod(1, bnf[6][0])
        for k in range(len(g[0])):
            if int(g[1][k]) % 2:
                y = y * alg(bnf, g[0][k])
        return y
    return alg(bnf, g)


def tira_quadrado_ideal(bnf, y):
    """y -> y * t^2 com t pequeno escolhido para cancelar a parte quadrada do ideal (y)."""
    n = int(pari.poldegree(bnf[6][0]))
    fac = pari.idealfactor(bnf, y)
    I = pari.matid(n)
    for k in range(len(fac[0])):
        e = int(fac[1][k])
        h = e // 2 if e >= 0 else -((-e) // 2)
        if h:
            I = pari.idealmul(bnf, I, pari.idealpow(bnf, fac[0][k], h))
    red = pari.idealred(bnf, [pari.idealinv(bnf, I), pari(1)])
    t = alg(bnf, red[1])
    def altura_norma(z):
        N = pari.norm(z)
        return abs(int(pari.numerator(N))) * abs(int(pari.denominator(N)))
    cands = [y*t*t, y/(t*t), y]
    return min(cands, key=altura_norma)


def reduz_mod_quadrados(bnf, x, usa_unidades=True):
    """Devolve (y, q) com x = y*q e q quadrado no corpo. Usa S-unidades (S = suporte de x),
    expoentes mod 2 na forma fatorada (nunca expande unidades grandes)."""
    x = alg(bnf, x)
    fac = pari.idealfactor(bnf, x)
    S = [fac[0][k] for k in range(len(fac[0]))]
    U = pari.bnfunits(bnf, S)
    e = pari.bnfisunit(bnf, x, U)
    gens = U[0]
    y = pari.Mod(1, bnf[6][0])
    for k in range(len(gens)):
        if int(pari.lift(e[k])) % 2:
            y = y * famat_mod2(bnf, gens[k])
    y = tira_quadrado_ideal(bnf, y)
    if usa_unidades:
        for _ in range(4):
            y2, ex = reduz_por_unidades(bnf, y, 2)
            if all(e == 0 for e in ex) or tam(bnf, y2) >= tam(bnf, y):
                break
            y = y2
    return y, x / y


def tam(bnf, x):
    """Tamanho de x em digitos, medido nas coordenadas da base inteira do corpo."""
    c = pari.nfalgtobasis(bnf, alg(bnf, x))
    return max(len(str(c[k])) for k in range(len(c)))


def reduz_base_K(vecs, polK):
    """vecs: lista de vetores (mesmo comprimento m) sobre K = Q[w]/polK (grau 2).
    Devolve uma base K-linear do mesmo K-espaco formada por vetores inteiros curtos (saturacao + LLL em Z^{2m})."""
    wK = pari.Mod(pari("w"), polK)
    m = len(vecs[0])
    cols = []
    for u in vecs:
        for mult in (pari.Mod(1, polK), wK):
            col = []
            for x in u:
                l = pari.lift(x*mult)
                col += [pari.polcoef(l, 0), pari.polcoef(l, 1)]
            den = 1
            for c in col:
                den = int(pari.lcm(den, pari.denominator(c)))
            cols.append([c*den for c in col])
    M = pari.matrix(2*m, len(cols), [cols[c][r] for r in range(2*m) for c in range(len(cols))])
    M = pari.matrixqz(M, -2)
    M = M * pari.qflll(M)
    out = []
    for c in range(len(M)):
        v = [pari.Mod(M[c][2*r] + M[c][2*r+1]*pari("w"), polK) for r in range(m)]
        test = out + [v]
        T = pari.matrix(m, len(test), [test[k][r] for r in range(m) for k in range(len(test))])
        if int(pari.matrank(T)) == len(test):
            out.append(v)
        if len(out) == len(vecs):
            break
    assert len(out) == len(vecs)
    return out
