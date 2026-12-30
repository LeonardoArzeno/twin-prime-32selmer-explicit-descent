"""Equacao de norma modulo quadrados por algebra linear sobre F_2 nas S-unidades (forma fatorada).

Dado L/F (corpos de numeros com bnf), a aplicacao norma N: L -> F e um alvo t em F^*, procura
Z em L^* com N(Z) = t * (quadrado de F).  Nada de unidades por extenso: so expoentes mod 2."""
from cypari import pari
from nf_util import alg, famat_mod2


def _gens_classe(bnf):
    """Primos racionais que aparecem nos geradores do grupo de classes (para S gerar Cl/2)."""
    out = set()
    gens = bnf[7][0][2]
    for k in range(len(gens)):
        fa = pari.idealfactor(bnf, gens[k])
        for i in range(len(fa[0])):
            out.add(int(fa[0][i][0]))
    return out


def primos_auxiliares(bnfF, quantos, evitar, inicio=10007):
    """Primos de grau 1 de F acima de primos racionais >= inicio (fora de `evitar`)."""
    out = []
    ell = inicio
    while len(out) < quantos:
        ell = int(pari.nextprime(ell + 1))
        if ell in evitar:
            continue
        for P in pari.idealprimedec(bnfF, ell):
            if int(P[3]) == 1 and int(P[2]) == 1:
                out.append((P, pari.nfmodprinit(bnfF, P), ell))
    return out


def _vetor(bnfF, SF, aux, x):
    """Imagem de x em F(S,2), para x = S-unidade * quadrado: paridades das valorizacoes em S e
    caracteres quadraticos em primos auxiliares de grau 1. Devolve None se x nao for unidade em algum auxiliar."""
    x = alg(bnfF, x)
    v = [int(pari.idealval(bnfF, x, P)) % 2 for P in SF]
    for (P, modpr, ell) in aux:
        if int(pari.idealval(bnfF, x, P)) != 0:
            return None
        v.append(0 if bool(pari.nfmodpr(bnfF, x, modpr).issquare()) else 1)
    return v


def resolve_norma_mod2(bnfL, bnfF, norma, alvo, primos_Q, verbose=False, n_aux=None):
    """norma: funcao L -> F em elementos explicitos (t_POLMOD). Devolve Z em L com norma(Z)/alvo quadrado em F
    (o chamador confere a igualdade exata), ou None se o sistema linear sobre F_2 nao tem solucao."""
    primos = set(primos_Q) | _gens_classe(bnfL) | _gens_classe(bnfF)
    SL, SF = [], []
    for ell in sorted(primos):
        SL += list(pari.idealprimedec(bnfL, ell))
        SF += list(pari.idealprimedec(bnfF, ell))
    UL = pari.bnfunits(bnfL, SL)
    gens = [famat_mod2(bnfL, g) for g in UL[0]]
    normas = [norma(g) for g in gens]
    alvo = alg(bnfF, alvo)
    if n_aux is None:
        n_aux = len(SF) + int(pari.poldegree(bnfF[6][0])) + 40
    while True:
        aux = primos_auxiliares(bnfF, n_aux, primos)
        cols = [_vetor(bnfF, SF, aux, x) for x in normas]
        b = _vetor(bnfF, SF, aux, alvo)
        ruins = set()
        if b is None or any(c is None for c in cols):
            # tira os auxiliares onde algum elemento nao e unidade
            for x in normas + [alvo]:
                for i, (P, modpr, ell) in enumerate(aux):
                    if int(pari.idealval(bnfF, x, P)) != 0:
                        ruins.add(ell)
            primos = primos | ruins
            continue
        break
    n, m = len(b), len(cols)
    M = pari.matrix(n, m, [pari.Mod(cols[c][r], 2) for r in range(n) for c in range(m)])
    try:
        sol = pari.matinverseimage(M, pari.Col([pari.Mod(x, 2) for x in b]))
    except Exception:
        return None
    if len(sol) == 0:
        return None
    Z = pari.Mod(1, bnfL[6][0])
    usados = 0
    for c in range(m):
        if int(pari.lift(sol[c])) % 2:
            Z = Z * gens[c]; usados += 1
    if verbose:
        print(f"   [norma mod 2: {m} geradores, {n} coordenadas ({len(SF)} valorizacoes + {len(aux)} caracteres), {usados} usados]", flush=True)
    return Z


def raiz_em(bnf, x):
    r = pari.nfroots(bnf, pari("x^2") - pari.lift(alg(bnf, x)))
    return None if len(r) == 0 else pari.Mod(pari.lift(r[0]), bnf[6][0])
