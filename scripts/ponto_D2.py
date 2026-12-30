"""ponto_D2.py -- ponto racional de D_2 = {x^T M1 x = x^T M2 x = 0} (controles de posto 2).

  busca_t(data, B): busca direta; fixa (x2 : x3) = (a : b) de altura <= B, elimina x1, raizes racionais em x0."""
import sys, os, time, math
PASTA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PASTA)
sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
sys.set_int_max_str_digits(0)
from cypari import pari


def _primitivo(v):
    den = 1
    for c in v: den = math.lcm(den, int(pari.denominator(c)))
    w = [int(c*den) for c in v]
    g = 0
    for c in w: g = math.gcd(g, abs(c))
    return [c // g for c in w]


def em_D2(M1, M2, x):
    f = sum(M1[i][j]*x[i]*x[j] for i in range(4) for j in range(4))
    g = sum(M2[i][j]*x[i]*x[j] for i in range(4) for j in range(4))
    return f == 0 and g == 0


def busca_t(data, B, quantos=1, verbose=True):
    M1, M2 = data["M1"], data["M2"]
    X0, X1 = pari("X0"), pari("X1")
    achados = []
    pares = [(1, 0), (0, 1)]
    for h in range(1, B + 1):
        for a in range(-h, h + 1):
            for b in range(1, h + 1):
                if max(abs(a), b) == h and math.gcd(a, b) == 1:
                    pares.append((a, b))
    t0 = time.time()
    for (a, b) in pares:
        vec = [X0, X1, pari(a), pari(b)]
        f = sum(M1[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
        g = sum(M2[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
        R = pari.polresultant(f, g, "X1")
        if R == 0: continue
        fa = pari.factor(R)
        for k in range(len(fa[0])):
            fk = fa[0][k]
            if int(pari.poldegree(fk)) != 1: continue
            x0 = -pari.polcoef(fk, 0)/pari.polcoef(fk, 1)
            d = pari.gcd(pari.subst(f, "X0", x0), pari.subst(g, "X0", x0))
            if int(pari.poldegree(d)) < 1: continue
            fd = pari.factor(d)
            for kk in range(len(fd[0])):
                if int(pari.poldegree(fd[0][kk])) != 1: continue
                x1 = -pari.polcoef(fd[0][kk], 0)/pari.polcoef(fd[0][kk], 1)
                pt = _primitivo([x0, x1, pari(a), pari(b)])
                if em_D2(M1, M2, pt) and pt not in achados:
                    achados.append(pt)
                    if verbose: print(f"   ponto de D_2(Q): {pt}  [{time.time()-t0:.1f}s]", flush=True)
                    if len(achados) >= quantos: return achados
    return achados


def _raizes_racionais(pol, var):
    out = []
    if pol == 0: return out
    fa = pari.factor(pol)
    for k in range(len(fa[0])):
        fk = fa[0][k]
        if int(pari.poldegree(fk, var)) == 1:
            out.append(-pari.polcoef(fk, 0, var)/pari.polcoef(fk, 1, var))
    return out


def _eh_quadrado_Q(x):
    x = pari(x)
    if x < 0: return False
    n, d = int(pari.numerator(x)), int(pari.denominator(x))
    return math.isqrt(n)**2 == n and math.isqrt(d)**2 == d


def levanta_de_E(data, verbose=True, esforco=1):
    """Ponto de D_2(Q) levantando um ponto de E'(Q) por D_1: Y^2 = s*det(M1 X + M2).
    Devolve (ponto, descricao). O ponto e' conferido por igualdade exata (em_D2)."""
    p, q = data["p"], data["q"]
    A, B = data["M1"], data["M2"]
    X = pari("X")
    AX = pari.matrix(4, 4, [A[r][c]*X + B[r][c] for r in range(4) for c in range(4)])
    g = pari.matdet(AX)
    a, b, c, d, e = [pari.polcoef(g, 4-k) for k in range(5)]
    I = 12*a*e - 3*b*d + c*c
    J = 72*a*c*e - 27*a*d*d - 27*b*b*e + 9*b*c*d - 2*c*c*c
    c4 = 16*(4*(p+2)**2 - 3*q*q)
    c6 = 64*(p+2)*(9*q*q - 8*(p+2)**2)
    esc = (J*c4)/(2*c6*I)                       # = u^2 se Y^2 = g ; = -u^2 se Y^2 = -g
    s = 1 if _eh_quadrado_Q(esc) else -1
    assert _eh_quadrado_Q(s*esc), "jacobiana de D_1 nao e' E' sobre Q"
    u2 = s*esc
    u = pari(math.isqrt(int(pari.numerator(u2))))/pari(math.isqrt(int(pari.denominator(u2))))
    if s < 0:
        g = -g; a, b, c, d, e = -a, -b, -c, -d, -e; J = -J
    g4 = (3*b*b - 8*a*c)*X**4 + 4*(b*c - 6*a*d)*X**3 + 2*(2*c*c - 24*a*e - 3*b*d)*X**2 + 4*(c*d - 6*b*e)*X + (3*d*d - 8*c*e)
    # quadricas T1, T2:  adj(adj(A) X + adj(B)) = a^2 A X^3 + a T1 X^2 + e T2 X + e^2 B
    Am = pari.matrix(4, 4, [A[r][c_] for r in range(4) for c_ in range(4)])
    Bm = pari.matrix(4, 4, [B[r][c_] for r in range(4) for c_ in range(4)])
    aA, eB = pari.matdet(Am), pari.matdet(Bm)
    W = pari.matadjoint(pari.matadjoint(Am)*X + pari.matadjoint(Bm))
    T1 = [[pari.polcoef(W[r][c_], 2)/aA for c_ in range(4)] for r in range(4)]
    T2 = [[pari.polcoef(W[r][c_], 1)/eB for c_ in range(4)] for r in range(4)]
    for r in range(4):
        for c_ in range(4):
            assert pari.polcoef(W[r][c_], 3) == aA*aA*A[r][c_] and pari.polcoef(W[r][c_], 0) == eB*eB*B[r][c_]
    if verbose: print(f"   quartica: sinal {s:+d}, u = {u}; T1, T2 prontos", flush=True)
    E = pari.ellinit([0, 2*(p+2), 0, q*q, 0])
    rk = pari.ellrank(E, esforco)
    gens = [rk[3][k] for k in range(len(rk[3]))]
    if verbose: print(f"   E'(Q): posto entre {rk[0]} e {rk[1]}; {len(gens)} geradores; alturas {[round(float(pari.ellheight(E, P)), 2) for P in gens]}", flush=True)
    assert len(gens) >= 1
    T0 = pari("[0,0]")
    cands = []
    coefs = (0, 1, -1, 2) if len(gens) >= 2 else (0,)
    for a1 in (1, -1, 0, 2):
        for b1 in coefs:
            for c1 in (0, 1):
                R = pari.ellmul(E, gens[0], a1)
                if len(gens) >= 2: R = pari.elladd(E, R, pari.ellmul(E, gens[1], b1))
                if c1: R = pari.elladd(E, R, T0)
                if len(R) < 2 or R[1] == 0: continue
                cands.append((float(pari.ellheight(E, R)), (a1, b1, c1), R))
    cands.sort(key=lambda z: z[0])
    X0v, X1v = pari("X0"), pari("X1")
    t = pari("t")
    vec = [X0v, X1v, t, pari(1)]
    fq = sum(A[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
    gq = sum(B[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
    t1q = sum(T1[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
    t2q = sum(T2[i][j]*vec[i]*vec[j] for i in range(4) for j in range(4))
    R1 = pari.polresultant(fq, gq, "X1")
    for h_, abc, R in cands:
        xs = 36*R[0] + 24*(p+2)
        XE = u*u*xs
        pol = 3*g4 - 4*XE*g
        raizes = _raizes_racionais(pol*pari.denominator(pari.content(pol)), "X")
        raizes = [r for r in raizes if _eh_quadrado_Q(pari.subst(g, "X", r))]
        if not raizes: continue
        if verbose: print(f"   R = {abc} (altura {h_:.2f}) levanta a D_1: X = {raizes}", flush=True)
        for Xr in raizes:
            for nome, hq in (("T1+X T2", t1q + Xr*t2q), ("T1-X T2", t1q - Xr*t2q), ("T2+X T1", t2q + Xr*t1q), ("T2-X T1", t2q - Xr*t1q)):
                R2 = pari.polresultant(fq, hq, "X1")
                Rt = pari.polresultant(R1, R2, "X0")
                if Rt == 0: continue
                Rt = Rt/pari.content(Rt)
                for tv in _raizes_racionais(Rt, "t"):
                    G0 = pari.gcd(pari.subst(R1, "t", tv), pari.subst(R2, "t", tv))
                    for x0 in _raizes_racionais(G0, "X0"):
                        f1 = pari.subst(pari.subst(fq, "t", tv), "X0", x0)
                        g1 = pari.subst(pari.subst(gq, "t", tv), "X0", x0)
                        for x1 in _raizes_racionais(pari.gcd(f1, g1), "X1"):
                            pt = _primitivo([x0, x1, tv, pari(1)])
                            if em_D2(A, B, pt):
                                return pt, dict(coset=list(abc), altura=h_, X_D1=str(Xr), sinal_quartica=s, forma=nome,
                                                ponto_E=[str(R[0]), str(R[1])])
    return None, None


if __name__ == "__main__":
    from d2_reduzido import build_D2_reduzido
    p = int(sys.argv[1])
    pari.allocatemem(512*10**6, 4*10**9, silent=True)
    data = build_D2_reduzido(p)
    t0 = time.time()
    pt, info = levanta_de_E(data)
    print(f"[{p}] ponto de D_2(Q): {pt}\n     {info}  [{time.time()-t0:.1f}s]", flush=True)
