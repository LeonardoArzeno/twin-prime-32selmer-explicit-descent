"""Pontos locais de C_8: raiz quadrada em M_2 (x) Q_v por idealstar/ideallog + CRT + Newton."""
import itertools
from cypari import pari
from nf_util import alg
_POL = pari("(n)->n.pol")


def _coords_mod(nf, x, v, M):
    """Coordenadas de x na base inteira, reduzidas mod v^M (x deve ser v-inteiro)."""
    c = pari.nfalgtobasis(nf, x)
    mod = v**M
    out = []
    for k in range(len(c)):
        num, den = int(pari.numerator(c[k])), int(pari.denominator(c[k]))
        assert den % v != 0, "elemento nao v-inteiro"
        out.append((num * pow(den, -1, mod)) % mod)
    return pari.nfbasistoalg(nf, pari.Col(out))


def raizes_locais(nf, c, v, N):
    """c em M_2, quadrado local em todo primo acima de v. Devolve a lista de TODAS as raizes z (uma por
    escolha de sinal em cada primo acima de v, modulo sinal global) com z^2 = c em M_2 (x) Q_v, a precisao ~v^N."""
    c = alg(nf, c)
    prs = list(pari.idealprimedec(nf, v))
    vals = [int(pari.idealval(nf, c, P)) for P in prs]
    if any(a % 2 for a in vals):
        return []
    if any(vals):
        fa = pari.matrix(len(prs), 2, [x for P, a in zip(prs, vals) for x in (P, a // 2)])
        t = alg(nf, pari.idealappr(nf, fa))
        # idealappr so garante valorizacao >= nos outros primos; aqui todos os primos acima de v estao na lista
    else:
        t = pari.Mod(1, _POL(nf))
    u = c / (t * t)
    locais = []
    for P in prs:
        e = int(P[2])
        if v != 2:
            # raiz no corpo residual (sem potencias gigantes no corpo global); Newton levanta depois
            modpr = pari.nfmodprinit(nf, P)
            ub = pari.nfmodpr(nf, u, modpr)
            if not bool(ub.issquare()):
                return []
            r = alg(nf, pari.nfmodprlift(nf, pari.sqrt(ub), modpr))
            locais.append((P, 1, r))
            continue
        m = 2*e + 1 if v == 2 else 1
        bid = pari.idealstar(nf, pari.idealpow(nf, P, m), 2)
        lg = pari.ideallog(nf, u, bid)
        cyc, gens = bid[1][1], bid[1][2]
        r = pari.Mod(1, _POL(nf))
        for i in range(len(cyc)):
            ci, li = int(cyc[i]), int(lg[i])
            if ci % 2 == 0:
                if li % 2:
                    return []
                h = li // 2
            else:
                h = (li * ((ci + 1) // 2)) % ci
            if h:
                r = r * alg(nf, gens[i])**h
        locais.append((P, m, r))
    saida = []
    for sinais in itertools.product((1, -1), repeat=len(prs) - 1):
        sinais = (1,) + sinais
        fa = pari.matrix(len(prs), 2, [x for (P, m, r) in locais for x in (P, m + (4 if v == 2 else 1))])
        z = alg(nf, pari.idealchinese(nf, fa, [sg * r for sg, (P, m, r) in zip(sinais, locais)]))
        M = N + 8
        z = _coords_mod(nf, z, v, M)
        uu = u
        for _ in range(60):
            z_new = (z + uu / z) / 2
            z_new = _coords_mod(nf, z_new, v, M)
            d = z_new * z_new - uu
            if d == 0:
                z = z_new; break
            ok = all(int(pari.idealval(nf, d, P)) >= int(P[2]) * N for P in prs)
            z = z_new
            if ok:
                break
        else:
            continue
        d = z * z - uu
        if d != 0 and not all(int(pari.idealval(nf, d, P)) >= int(P[2]) * N for P in prs):
            continue
        saida.append((sinais, z * t))
    return saida


def y_de_z(z, v, N):
    """Coordenadas (y_0..y_3) de z = sum y_k s^k como inteiros primitivos mod v^N."""
    l = pari.lift(z)
    co = [pari.polcoef(l, k) for k in range(4)]
    mv = min(int(pari.valuation(x, v)) for x in co if x != 0)
    mod = v**N
    out = []
    for x in co:
        x = x / pari(v)**mv
        num, den = int(pari.numerator(x)), int(pari.denominator(x))
        out.append((num * pow(den, -1, mod)) % mod)
    return out
