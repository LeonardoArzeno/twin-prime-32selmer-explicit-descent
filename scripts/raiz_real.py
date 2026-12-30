"""Raiz quadrada num corpo totalmente real Galois de grau n (aqui Omega', n = 8): imersoes reais + arredondamento.
O candidato e' conferido por igualdade exata; devolve None se o elemento nao e' quadrado."""
from cypari import pari

_cache = {}
_ZK = pari("(n)->n.zk")
_RND = pari("(x)->round(x)")


def _dados(nf, P, bits):
    key = (str(P), bits)
    if key not in _cache:
        _cache.clear()
        var = str(pari.variable(P))
        n = int(pari.poldegree(P))
        rhos = [pari.real(r) for r in pari.polroots(pari.subst(P, var, "x"), precision=bits)]
        zk_ = _ZK(nf); zk = [zk_[j] for j in range(n)]
        W = pari.matrix(n, n, [pari.subst(pari.lift(zk[j]), var, rhos[i]) for i in range(n) for j in range(n)])
        _cache[key] = (var, n, rhos, W**(-1))
    return _cache[key]


def raiz_real(nf, P, c):
    if c == 0:
        return pari.Mod(0, P)
    cb = pari.nfalgtobasis(nf, c)
    d = int(pari.denominator(cb))
    C = c*d*d
    Cb = pari.nfalgtobasis(nf, C)
    dig = max(len(str(Cb[k])) for k in range(len(Cb)))
    bits = 512
    while bits < int(3.33*dig) + 400: bits *= 2
    var, n, rhos, Winv = _dados(nf, P, bits)
    lC = pari.lift(C)
    rs = []
    for i in range(n):
        ci = pari.subst(lC, var, rhos[i])
        if int(pari.sign(ci)) <= 0:
            return None
        rs.append(pari.sqrt(ci))
    lim = pari(2)**(-60)
    for mask in range(1 << (n - 1)):
        vec = pari.Col([rs[0]] + [(-rs[i] if (mask >> (i - 1)) & 1 else rs[i]) for i in range(1, n)])
        co = Winv*vec
        rd = [_RND(co[k]) for k in range(n)]
        if any(pari.abs(co[k] - rd[k]) > lim for k in range(n)):
            continue
        s = pari.nfbasistoalg(nf, pari.Col(rd))
        if s*s == C:
            return s/d
    return None


if __name__ == "__main__":
    import sys, time, random
    from cones import corpo_Omega
    from norma_mod2 import raiz_em
    pari.allocatemem(512*10**6, 4*10**9, silent=True)
    Om, P8 = corpo_Omega(4273, -25)
    b = pari.Mod(pari("b"), P8)
    random.seed(1)
    for dig in (50, 2000, 8000):
        x = sum(pari(random.randrange(-10**dig, 10**dig))/pari(random.randrange(1, 10**6))*b**i for i in range(8))
        c = x*x
        t = time.time(); r = raiz_real(Om, P8, c); t1 = time.time() - t
        ok = r is not None and (r == x or r == -x)
        nq = raiz_real(Om, P8, c*(b + 3))
        t = time.time()
        r2 = raiz_em(Om, c) if dig <= 2000 else None
        t2 = time.time() - t
        print(f"{dig} digitos: raiz_real {t1:.2f}s ok={ok}; nao-quadrado -> {nq}; nfroots {t2:.2f}s", flush=True)
