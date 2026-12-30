#!/usr/bin/env python3
"""ct32.py p [indice_xi] -- emparelhamento de Cassels-Tate 8x2 em E'_p (32-Selmer de E_p), so algebra.

  CT_32 = prod_v prod_{u | v} ( q_j(r(y_v)) * w(y_v), gamma )_{Omega'_u},   y_v em C_8^{sinal}(Q_v).

Sem L-funcoes. Os grupos de classes do PARI (bnfinit) sao usados so para ACHAR objetos; cada objeto
usado na formula e' conferido depois por igualdade exata (conica, norma de gamma, identidades de D_2)."""
import sys, os, time, json, math
PASTA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PASTA)
sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
sys.set_int_max_str_digits(0)
from cypari import pari
from nf_util import alg, tam, reduz_mod_quadrados
from d2_reduzido import build_D2_reduzido
from run_32selmer import nivel_K, feixe_theta
from run_16selmer import eval_qvec
from stamminger_C8 import compute_fake_8selmer, build_explicit_C8, sample_local_points_D2, is_square_in_M2_pr
from certify_C8_32selmer import eval_quartic
from cones import estrutura_cones
from conica import resolve_conica
from conica_biquad import resolve_conica_biquad
from gama import alvo_a
from norma_mod2 import resolve_norma_mod2, raiz_em
from emparelha import eps_theta, prepara_w, plano_tangente, hilbert_Om, L2, N_sigma
from c8_local import raizes_locais, y_de_z
from ponto_D2 import levanta_de_E
from lugar_real import simbolo_real_estavel


def fatores_primos(n, lim=10**7):
    n = abs(int(n))
    if n <= 1:
        return set(), 1
    f = pari.factor(n, lim)
    ps, resto = set(), 1
    for k in range(len(f[0])):
        q = int(f[0][k])
        if q < lim or pari.isprime(q):
            ps.add(q)
        else:
            resto *= q
    return ps, resto


def primos_de(x, lim=10**7):
    x = pari(x)
    a, ra = fatores_primos(pari.numerator(x), lim)
    b, rb = fatores_primos(pari.denominator(x), lim)
    return a | b, ra * rb


def executa(p, idx_xi=0, sinal=1, cone=0, modo="conica", lugares_extra=(3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97), verbose=True, u_dado=None, so_lugares=None, depura=False):
    T0 = time.time()
    q = p - 2
    log = lambda *a: print(*a, flush=True) if verbose else None
    data = build_D2_reduzido(p)
    dr, di = data["dr"], data["di"]
    M2 = data["M2_bnf"]; ell1 = data["ell1"]
    sel8 = compute_fake_8selmer(data)
    xi = sel8[idx_xi]
    G1, G2, G3p, G3m, r_forms = build_explicit_C8(data, xi)
    K_bnf, w_K, out = nivel_K(data)
    polK = K_bnf[6][0]
    et = eps_theta(data, w_K)
    o = out[et]
    log(f"[{p}] eps de theta = {et:+d}; |Sel_fake(D_2)| = {len(sel8)}; xi #{idx_xi}; componente C_8^{'+' if sinal > 0 else '-'}")
    qs, S0, S1 = feixe_theta(data, o)
    st = estrutura_cones(p, di, S0, S1)
    Om, P8, toO, wO = st["Om"], st["P8"], st["toO"], st["wO"]
    # ---- conica do cone
    j = cone
    ks = [k for k in range(4) if k != j]
    info_pt = None
    if modo == "ponto":
        # Atalho 1: ponto racional P de D_2 -> m(P) = (q_0(P),...,q_3(P)) esta' em todos os cones
        pt, info_pt = levanta_de_E(data, verbose=verbose)
        assert pt is not None, "sem ponto racional em D_2"
        mP = [toO(eval_qvec(qs[i], [pari(c) for c in pt])) for i in range(4)]
        Vm = pari.matrix(4, 4, [st["Vs"][k][r] for r in range(4) for k in range(4)])
        sol = pari.matsolve(Vm, pari.Col(mP))
        uu = [sol[k] for k in range(4)]
        for r in range(4):
            assert sum(uu[k]*st["Vs"][k][r] for k in range(4)) == mP[r]
        for jj in range(4):
            assert sum(st["C"][jj][k]*uu[k]*uu[k] for k in range(4) if k != jj) == 0, "m(P) fora do cone"
        info_pt["ponto_D2"] = [int(c) for c in pt]
        log(f"[{p}] ponto racional de D_2: {pt}; m(P) esta' nos 4 cones (igualdade exata)")
    melhor = None
    for (k1, k2, k3) in ((ks[0], ks[1], ks[2]), (ks[0], ks[2], ks[1]), (ks[1], ks[2], ks[0])):
        Dr = reduz_mod_quadrados(Om, -st["C"][j][k2]/st["C"][j][k1])[0]
        fa = pari.idealfactor(Om, Dr)
        imp = sorted({int(fa[0][i][0]) for i in range(len(fa[0])) if int(fa[1][i]) % 2})
        neg = [int(x) for x in pari.nfeltsign(Om, Dr)].count(-1)
        nota = (len(imp), -neg)
        if melhor is None or nota < melhor[0]:
            melhor = (nota, (k1, k2, k3))
    k1, k2, k3 = melhor[1]
    rot = f"{p}_{'p' if et > 0 else 'm'}_{j}_{k1}{k2}{k3}"
    if modo == "biquad":
        k1, k2, k3 = [k for k in range(4) if k != j]
        rot = f"{p}_{'p' if et > 0 else 'm'}_{j}_{k1}{k2}{k3}_bq"
    if modo == "ponto":
        u = [uu[k1], uu[k2], uu[k3]]
    elif modo == "biquad":
        u = resolve_conica_biquad(Om, P8, st["C"][j][k1], st["C"][j][k2], st["C"][j][k3], [2, p, q], rot, PASTA, verbose=verbose)
    elif u_dado is not None:
        u = u_dado(st, j, (k1, k2, k3))
    else:
        u = resolve_conica(Om, P8, st["C"][j][k1], st["C"][j][k2], st["C"][j][k3], [2, p, q], rot, PASTA, verbose=verbose)
    assert st["C"][j][k1]*u[0]*u[0] + st["C"][j][k2]*u[1]*u[1] + st["C"][j][k3]*u[2]*u[2] == 0, "ponto fora da conica"
    variante = int(os.environ.get("CT32_VARIANTE", "0"))
    if variante:
        # outro ponto da MESMA conica: segunda intersecao da reta por u e por um ponto fixo v (u' = Q(v) u - 2 B(u,v) v)
        bO_ = pari.Mod(pari(str(pari.variable(P8))), P8)
        um_ = pari.Mod(1, P8)
        vv = {1: [um_, um_, 0*um_], 2: [0*um_, um_, um_], 3: [um_, bO_, um_], 4: [um_ + bO_, um_, 2*um_]}[variante]
        cc = [st["C"][j][k1], st["C"][j][k2], st["C"][j][k3]]
        Qv = sum(cc[i_]*vv[i_]*vv[i_] for i_ in range(3))
        Buv = sum(cc[i_]*u[i_]*vv[i_] for i_ in range(3))
        assert Qv != 0 and Buv != 0
        u = [Qv*u[i_] - 2*Buv*vv[i_] for i_ in range(3)]
        assert sum(cc[i_]*u[i_]*u[i_] for i_ in range(3)) == 0, "variante fora da conica"
        log(f"[{p}] variante {variante}: outro ponto da mesma conica (igualdade exata)")
    t = plano_tangente(st, j, (k1, k2, k3), u)
    qj = [sum(t[i]*toO(qs[i][m]) for i in range(4)) for m in range(10)]
    tam0 = max(tam(Om, c) for c in qj if c != 0)
    # normaliza o conteudo de q_j (multiplica por uma constante de Omega': nao muda o produto global dos simbolos)
    # conteudo MODULO o ideal de D_2: quociente Z^10 / sat<F_2, G_2> = Z^8 (base inteira do nucleo a esquerda de [F_2 G_2])
    A2 = pari.matrix(10, 2, [x_ for r_ in range(10) for x_ in (data["f2_q"][r_], data["g2_q"][r_])])
    Kint = pari.matkerint(pari.mattranspose(A2))
    assert len(Kint) == 8
    def mod_I(qv):
        return [sum(Kint[i_][m_]*qv[m_] for m_ in range(10)) for i_ in range(8)]
    def conteudo_I(qv):
        Ic_ = None
        for c in mod_I(qv):
            if c != 0:
                h = pari.idealhnf(Om, c)
                Ic_ = h if Ic_ is None else pari.idealadd(Om, Ic_, h)
        return Ic_
    Ic = conteudo_I(qj)
    esc_q = alg(Om, pari.idealred(Om, [pari.idealinv(Om, Ic), pari(1)])[1])
    qj = [c*esc_q for c in qj]
    t = [c*esc_q for c in t]
    log(f"[{p}] plano tangente: tamanho dos coeficientes de q_j = {tam0} -> {max(tam(Om, c) for c in qj if c != 0)} (conteudo normalizado)")
    # ---- gamma
    a, x_bc, y_bc = alvo_a(p, w_K)
    auts = [pari.Mod(pari.lift(g), P8) for g in pari.nfgaloisconj(Om)]
    fix = [g for g in auts if pari.subst(pari.lift(wO), "b", g) == wO]
    assert len(fix) == 4
    Mx = pari.matrix(8, 2, [pari.polcoef(pari.lift(v_), r) for r in range(8) for v_ in (pari.Mod(1, P8), wO)])
    def normaK(z):
        l = pari.lift(z); N = pari.Mod(1, P8)
        for g in fix: N = N * pari.subst(l, "b", g)
        co = pari.matinverseimage(Mx, pari.Col([pari.polcoef(pari.lift(N), r) for r in range(8)]))
        assert len(co) == 2
        return co[0] + co[1]*w_K
    primos_g = sorted({2, p, q} | {int(f) for f in pari.factor(x_bc)[0]} | {int(f) for f in pari.factor(abs(dr))[0]} | {int(f) for f in pari.factor(abs(di))[0]})
    # classes admissiveis para o alvo: a = componente de e'_1; 2 = componente de delta(T_0); b2 = componente de e'_2
    # (somar e'_2 ou torcao a e'_1 nao muda <C_8, .>).  A constancia local dos simbolos confere a escolha.
    b2 = 2*(dr - et*w_K)
    gam, alvo_nome, alvo_g = None, None, None
    cands_g = [("a", a), ("2a", 2*a), ("a*b2", a*b2), ("2a*b2", 2*a*b2), ("-a", -a), ("-a*b2", -a*b2)]
    forca = os.environ.get("CT32_ALVO")          # so' para testes: forca uma classe (inclusive as nao admissiveis -a, -a*b2)
    cands_g = [c_ for c_ in cands_g if c_[0] == forca] if forca else cands_g[:4]
    for nome_g, cand in cands_g:
        g_ = resolve_norma_mod2(Om, K_bnf, normaK, cand, primos_g, verbose=verbose)
        if g_ is None:
            log(f"[{p}] alvo {nome_g}: nao e' norma de Omega'/K modulo quadrados (com este S)")
            continue
        g_ = reduz_mod_quadrados(Om, g_)[0]
        if raiz_em(K_bnf, normaK(g_)/cand) is not None:
            gam, alvo_nome, alvo_g = g_, nome_g, cand
            break
    assert gam is not None, "gamma: sem solucao"
    log(f"[{p}] gamma conferido: N_{{Omega'/K}}(gamma)/({alvo_nome}) e quadrado em K [a = q alpha_1^-, b2 = 2(dr - eps w)]; tamanho {tam(Om, gam)}")
    # ---- w
    k, a_xi, m, aw, wd = prepara_w(data, o, xi, et, sinal)

    def valor(y):
        """q_j(r(y)) * w(y) em Omega' (y inteiros)."""
        yp = [pari(int(c)) for c in y]
        x = [eval_qvec(r_forms[i], yp) for i in range(4)]
        wv = aw(yp)
        assert wv[1] == 0
        return eval_qvec(qj, x) * toO(wv[0])

    def pontos_locais(v, quantos=6, N=None, max_pts=40):
        if N is None:
            N = 40 if v == 2 else (14 if v < 1000 else 8)
        prs = list(pari.idealprimedec(M2, v)); cache = {}
        pts = sample_local_points_D2(data, v, max_pts=max_pts)
        cont = {"pts_D2": len(pts), "quadrado": 0, "raizes": 0, "passou": 0, "v1v3": []}
        if v == 2:
            kl = [1, -1, 3, -3, 2, -2, 6, -6]
        else:
            nr = next(g for g in range(2, v) if pow(g, (v-1)//2, v) == v-1)
            kl = [1, nr, v, nr*v]
        saida = []
        G3, G3o = (G3p, G3m) if sinal > 0 else (G3m, G3p)
        for pt in pts:
            val = sum(ell1[kk]*pt[kk] for kk in range(4))
            if val == 0: continue
            for kk in kl:
                cand = val*kk/xi
                if all(is_square_in_M2_pr(M2, cand, P, cache) for P in prs):
                    cont["quadrado"] += 1
                    for sinais, z in raizes_locais(M2, cand, v, N):
                        cont["raizes"] += 1
                        y = y_de_z(z, v, N)
                        g3 = eval_quartic(G3, y)
                        g3o = eval_quartic(G3o, y)
                        g1 = eval_quartic(G1, y)
                        v3 = 999 if g3 == 0 else int(pari.valuation(g3, v))
                        v3o = 999 if g3o == 0 else int(pari.valuation(g3o, v))
                        v1 = 999 if g1 == 0 else int(pari.valuation(g1, v))
                        if len(cont["v1v3"]) < 12: cont["v1v3"].append((v1, v3, v3o))
                        # componente: G3 da componente pedida quase zero, o da outra com valorizacao finita bem menor
                        if v1 >= N // 2 and v3 >= max(N // 4, 3) and v3 - v3o >= 3:
                            saida.append(y); cont["passou"] += 1
                    break
            if len(saida) >= quantos: break
        if depura or not saida:
            log(f"[{p}]      (v = {v}, N = {N}: {cont}; primos de M_2 acima: {[(int(P[2]), int(P[3])) for P in prs]})")
        return saida, N

    def simbolo_local(v, quantos=6):
        """Simbolos em ate' `quantos` pontos de C_8(Q_v). O valor so' e' conhecido ate' v^N: um ponto e' descartado
        se a valorizacao do valor chega perto da precisao; se sobram poucos, repete com mais precisao e mais pontos."""
        base = 40 if v == 2 else (14 if v < 1000 else 8)
        prs = pari.idealprimedec(Om, v)
        vals, precisao = [], None
        for extra, mp in ((0, 40), (14, 200), (40, 200), (90, 200)):
            N = base + extra
            ys, N = pontos_locais(v, quantos, N=N, max_pts=mp)
            vals = []
            lim = (N - 12) if v == 2 else (N - 3)
            for y in ys:
                x = valor(y)
                if x == 0: continue
                if any(int(pari.idealval(Om, x, P)) >= lim*int(P[2]) for P in prs):
                    continue
                vals.append(hilbert_Om(Om, x, gam, v))
            precisao = N
            if len(vals) >= min(4, quantos): break
        return vals, precisao

    # ---- conjunto de lugares
    ruins = {2, p, q} | set(data["S_bad"])
    origem = {}
    for v_ in ruins: origem.setdefault(int(v_), []).append("2pq / modelo de D_2")
    restos = []
    for nome, x in (("N(gamma)", pari.norm(gam)), ("N(xi)", pari.norm(xi)), ("c_Q", data["c_Q"]), ("a_xi", a_xi),
                    ("det M_ell", pari.matdet(data["M_ell"])), ("N(k)", pari.norm(k)), ("N(t0)", pari.norm(o["t0"])),
                    ("N(X)", pari.norm(o["Xr"])), ("disc Omega'", Om[6][2]), ("x_bc", x_bc), ("dr*di", dr*di)):
        ps, r = primos_de(x)
        ruins |= ps
        for v_ in ps: origem.setdefault(int(v_), []).append(nome)
        if r > 1: restos.append((nome, len(str(r))))
    # conteudos modulo I(D_2) de q_j e de f_K; divisores elementares de [F_2 G_2]
    for nome, x in (("conteudo q_j mod I(D_2)", pari.idealnorm(Om, conteudo_I(qj))),
                    ("conteudo f_K mod I(D_2)", pari.idealnorm(Om, conteudo_I([toO(c) for c in o["fK"]]))),
                    ("divisores elementares de [F_2 G_2]", pari.vecprod(pari.Vec([d_ for d_ in pari.matsnf(A2) if d_ != 0])))):
        ps, r = primos_de(x)
        ruins |= ps
        for v_ in ps: origem.setdefault(int(v_), []).append(nome)
        if r > 1: restos.append((nome, len(str(r))))
    ruins = sorted(ruins)
    if so_lugares is not None:
        ruins = [v_ for v_ in ruins if v_ in so_lugares]; lugares_extra = ()
    log(f"[{p}] lugares ruins (por construcao): {ruins}; cofatores nao fatorados: {restos}")
    res = {"p": p, "eps_theta": et, "xi": str(pari.lift(xi)), "sinal_C8": sinal, "cone": j, "par": [k1, k2, k3],
           "Omega_pol": str(P8), "gamma": str(pari.lift(gam)), "alvo_gamma": alvo_nome, "alvo_gamma_valor": str(pari.lift(alvo_g)), "a": str(pari.lift(a)), "dr": int(dr), "di": int(di), "k": str(pari.lift(k)),
           "t_plano": [str(pari.lift(c)) for c in t], "conica_u": [str(pari.lift(c)) for c in u],
           "lugares": {}, "cofatores_nao_fatorados": restos, "origem_dos_lugares_ruins": {str(k_): v_ for k_, v_ in sorted(origem.items())}}
    total = 1
    for v in ruins + [x for x in lugares_extra if x not in ruins]:
        t1 = time.time()
        vals, prec_v = simbolo_local(v)
        const = len(set(vals)) == 1
        sv = vals[0] if vals else None
        ruim = v in ruins
        log(f"[{p}]   v = {v:>8}{' (ruim)' if ruim else '       '}: simbolos em {len(vals)} pontos = {vals}  constante: {const}  [{time.time()-t1:.1f}s]  {origem.get(int(v), '')}")
        res["lugares"][str(v)] = {"simbolos": vals, "constante": const, "ruim": ruim, "origem": origem.get(int(v), []), "precisao_v_adica": prec_v}
        if vals and const:
            total *= sv
        else:
            total = None if total is None else total
            res.setdefault("problemas", []).append(v)
    res["produto_finito"] = total
    res["modo"] = modo
    res["variante_ponto_conica"] = variante
    res["ponto_racional"] = info_pt
    ctx = dict(Om=Om, P8=P8, gam=gam, valor=valor, data=data, xi=xi, r_forms=r_forms, a_xi=a_xi, sinal=sinal,
               qj=qj, toO=toO, wO=wO, wd=wd, m=m, o=o, et=et, G3p=G3p, G3m=G3m)
    t1 = time.time()
    rr, bits_r = simbolo_real_estavel(ctx, verbose=verbose)
    vals_r = [r[0] for r in rr]
    const_r = len(set(vals_r)) == 1
    log(f"[{p}]   v = infinito: simbolos em {len(vals_r)} pontos reais = {vals_r}  constante: {const_r}  [{time.time()-t1:.1f}s]")
    res["lugares"]["inf"] = {"simbolos": vals_r, "constante": const_r, "ruim": True, "bits": bits_r,
                             "sinais_gamma": rr[0][2] if rr else None}
    if not (vals_r and const_r):
        res.setdefault("problemas", []).append("inf")
    res["CT32"] = (total*vals_r[0]) if (total is not None and vals_r and const_r and not res.get("problemas")) else None
    res["tempo_s"] = round(time.time() - T0, 1)
    return res, ctx


if __name__ == "__main__":
    pari.allocatemem(1024*10**6, 8*10**9, silent=True)
    p = int(sys.argv[1])
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sinal = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    modo = sys.argv[4] if len(sys.argv) > 4 else "conica"
    cone = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    so = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else None
    res, ctx = executa(p, idx, sinal, cone=cone, modo=modo, so_lugares=so, depura=so is not None)
    if so is not None:
        print(f"[{p}] (execucao parcial, so' os lugares {so}; nada gravado)"); sys.exit(0)
    sufixo = ("_alvo_" + os.environ["CT32_ALVO"].replace("*", "x").replace("-", "menos")) if os.environ.get("CT32_ALVO") else ""
    var_ = ("_var" + os.environ["CT32_VARIANTE"]) if os.environ.get("CT32_VARIANTE", "0") != "0" else ""
    arq = os.path.join(PASTA, f"{'teste_' if sufixo else ''}ct32_{p}_xi{idx}_{'mais' if sinal > 0 else 'menos'}_{modo}_cone{cone}{var_}{sufixo}.json")
    json.dump(res, open(arq, "w", encoding="utf-8"), indent=1)
    print(f"[{p}] produto finito = {res['produto_finito']}; CT_32 (com o lugar real) = {res['CT32']}; problemas: {res.get('problemas')}  -> {arq}", flush=True)
