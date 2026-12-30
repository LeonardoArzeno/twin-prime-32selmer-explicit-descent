"""gamma em Omega' com N_{Omega'/K}(gamma) = a * k^2 * 2^e  (a = q*alpha_1^- ou o conjugado)."""
import sys, time, itertools
from cypari import pari
from nf_util import alg, famat_mod2


def alvo_a(p, w_K):
    sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
    from selmer16_32_lab import is_x2_32y2
    x_bc, y_bc = is_x2_32y2(p)
    q = p - 2
    alpha = (p + 8*y_bc) + (1 + 4*y_bc)*w_K
    assert pari.norm(alpha) == q*x_bc*x_bc
    return q*alpha, x_bc, y_bc


def prepara_norma(K_bnf, Om, P8, wO):
    """T = rnfisnorminit(K, pol relativo de Omega'/K) e o mapa da extensao relativa para Omega'."""
    polK = K_bnf[6][0]
    fac = pari.nffactor(K_bnf, P8.subst("b", "x"))
    b = pari.Mod(pari("b"), P8)
    rel = None
    for k in range(len(fac[0])):
        f = fac[0][k]
        val = sum(pari.subst(pari.lift(pari.polcoef(f, d)), "w", wO) * b**d for d in range(int(pari.poldegree(f)) + 1))
        if val == 0:
            rel = f
    assert rel is not None and int(pari.poldegree(rel)) == 4
    T = pari.rnfisnorminit(K_bnf, rel)
    def paraOm(xrel):
        l = pari.lift(xrel)
        return sum(pari.subst(pari.lift(pari.polcoef(l, d)), "w", wO) * b**d for d in range(int(pari.poldegree(l)) + 1))
    return T, rel, paraOm


def classes_K(K_bnf, primos_Q):
    S = []
    for ell in primos_Q:
        S += list(pari.idealprimedec(K_bnf, ell))
    U = pari.bnfunits(K_bnf, S)
    return [famat_mod2(K_bnf, g) for g in U[0]]


def acha_gamma(K_bnf, Om, P8, wO, a, primos_Q, verbose=True):
    T, rel, paraOm = prepara_norma(K_bnf, Om, P8, wO)
    gens = classes_K(K_bnf, primos_Q)
    t0 = time.time()
    n = 0
    for bits in itertools.product((0, 1), repeat=len(gens)):
        k = pari.Mod(1, K_bnf[6][0])
        for bt, g in zip(bits, gens):
            if bt: k = k*g
        for e2 in (1, 2):
            n += 1
            res = pari.rnfisnorm(T, a*k*k*e2)
            if res[1] == 1:
                gam = paraOm(res[0])
                if verbose:
                    print(f"   gamma achado na tentativa {n} ({time.time()-t0:.1f}s): fator 2^{e2-1}, bits {bits}", flush=True)
                return gam, k, e2
    if verbose:
        print(f"   nenhum gamma em {n} tentativas ({time.time()-t0:.1f}s)", flush=True)
    return None, None, None


if __name__ == "__main__":
    sys.set_int_max_str_digits(0)
    pari.allocatemem(512*10**6, 4*10**9, silent=True)
    from cones import corpo_Omega
    p, di = int(sys.argv[1]), int(sys.argv[2])
    q = p - 2
    K_bnf = pari.bnfinit(f"w^2 - {2*p}", 1)
    w_K = pari.Mod(pari("w"), K_bnf[6][0])
    Om, P8 = corpo_Omega(p, di)
    a, x_bc, y_bc = alvo_a(p, w_K)
    print("p =", p, " a = q*alpha =", pari.lift(a), " x,y =", x_bc, y_bc, " primos de x:", pari.factor(x_bc))
    primos = sorted({2, p, q} | {int(f) for f in pari.factor(x_bc)[0]})
    for wr in pari.nfroots(Om, pari(f"x^2-{2*p}")):
        wO = pari.Mod(pari.lift(wr), P8)
        for nome, alvo in (("a", a), ("a conj", pari.subst(pari.lift(a), "w", -w_K))):
            print(f" imersao w -> {str(pari.lift(wO))[:30]}..., alvo {nome}:", flush=True)
            gam, k, e2 = acha_gamma(K_bnf, Om, P8, wO, alvo, primos)
