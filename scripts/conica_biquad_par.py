"""conica_biquad_par.py -- Versao paralela de conica_biquad.py usando a decomposicao exata
   U_{K, S} = prod_k U_{K, G cup B_k}  (onde G gera Cl(K), |G| minimo ~ 5-7 ideais primos)
e cache em disco bnf_K3_<p>.bin para nunca recalcular bnfinit(K3, 1)."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor

PASTA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PASTA)
sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
sys.set_int_max_str_digits(0)


def _worker_bnfunits(args):
    bin_path, G_strs, B_strs, batch_idx, max_mb = args
    from cypari import pari as p
    p.allocatemem(128 * 10**6, max_mb * 10**6, silent=True)
    bnf = p(f'read("{bin_path.replace(chr(92), "/")}")')
    pol = bnf[6][0]
    S_loc = [p(s) for s in G_strs + B_strs]
    t0 = time.time()
    U = p.bnfunits(bnf, S_loc)
    out = []
    for g in U[0]:
        pairs = []
        if str(p.type(g)) == "t_MAT":
            for k in range(len(g[0])):
                el = g[0][k]
                if str(p.type(el)) == "t_COL":
                    el = p.nfbasistoalg(bnf, el)
                elif str(p.type(el)) != "t_POLMOD":
                    el = p.Mod(el, pol)
                pairs.append((str(p.lift(el)), int(g[1][k])))
        else:
            el = g
            if str(p.type(el)) == "t_COL":
                el = p.nfbasistoalg(bnf, el)
            elif str(p.type(el)) != "t_POLMOD":
                el = p.Mod(el, pol)
            pairs.append((str(p.lift(el)), 1))
        out.append(pairs)
    return batch_idx, out, time.time() - t0


def _minimal_clgp_gens(pari, bnf, S):
    """Retorna subconjunto pequeno G de S (mais fatores de clgp.gen se necessario) gerando Cl(bnf)."""
    cyc = [int(c) for c in bnf[7][0][1]]
    r = len(cyc)
    if r == 0:
        return []
    # Ordena S por norma crescente para escolher ideais de menor norma
    S_sorted = sorted(S, key=lambda P: int(P[0]) ** int(P[3]))
    # Diag(cyc) como colunas
    diag_cols = [[cyc[i] if i == j else 0 for i in range(r)] for j in range(r)]
    cur_cols = list(diag_cols)

    def idx_det(cols):
        M = pari.matrix(r, len(cols), [cols[c][i] for i in range(r) for c in range(len(cols))])
        H = pari.mathnf(M)
        d = 1
        for i in range(r):
            d *= int(H[i][i])
        return d

    cur_d = idx_det(cur_cols)
    G = []
    G_keys = set()
    for P in S_sorted:
        if cur_d == 1:
            break
        v = [int(x) for x in pari.bnfisprincipal(bnf, P, 0)]
        if all(x == 0 for x in v):
            continue
        nd = idx_det(cur_cols + [v])
        if nd < cur_d:
            cur_d = nd
            cur_cols.append(v)
            G.append(P)
            G_keys.add(str(P))
    # Fallback: se S nao gerou toda Cl(bnf), acrescenta fatores dos geradores oficiais
    if cur_d > 1:
        for g in bnf[7][0][2]:
            fa = pari.idealfactor(bnf, g)
            for i in range(len(fa[0])):
                P = fa[0][i]
                k = str(P)
                if k not in G_keys:
                    G_keys.add(k)
                    G.append(P)
    return G


def s_unidades_paralelo(pari, bnf, primos, bin_path, max_workers=5, batch_size=8, max_mb=1500, log=print, cache_json=None):
    """Calcula U_{K, S} em paralelo via U_S = prod_k U_{G cup B_k}, com cache em disco."""
    import json
    pol = bnf[6][0]
    S = []
    for ell in sorted(primos):
        S += list(pari.idealprimedec(bnf, ell))
    t0 = time.time()
    results = None
    primos_sorted = sorted(primos)
    if cache_json and os.path.exists(cache_json):
        ck = json.load(open(cache_json, encoding="utf-8"))
        if ck.get("primos") == primos_sorted:
            results = [(i_, g_) for i_, g_ in enumerate(ck["batches"])]
            log(f"      [S-unidades PARALELO carregado do cache {os.path.basename(cache_json)}: {len(S)} primos]", flush=True)
    if results is None:
        G = _minimal_clgp_gens(pari, bnf, S)
        G_keys = {str(P) for P in G}
        rest = [P for P in S if str(P) not in G_keys]
        if not rest:
            tasks = [(bin_path, [str(P) for P in G], [], 0, max_mb)]
        else:
            G_strs = [str(P) for P in G]
            tasks = [
                (bin_path, G_strs, [str(P) for P in rest[i:i + batch_size]], k, max_mb)
                for k, i in enumerate(range(0, len(rest), batch_size))
            ]
        log(f"      [S-unidades PARALELO: {len(S)} primos, |G|={len(G)}, {len(tasks)} lotes de <={batch_size} em {max_workers} workers]", flush=True)
        results = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            for b_idx, gens_out, dt in ex.map(_worker_bnfunits, tasks):
                log(f"         lote {b_idx+1}/{len(tasks)}: {len(gens_out)} geradores em {dt:.1f}s", flush=True)
                results.append((b_idx, gens_out))
        results.sort(key=lambda x: x[0])
        if cache_json:
            json.dump({"primos": primos_sorted, "batches": [g_ for _, g_ in results]}, open(cache_json, "w", encoding="utf-8"))

    bases, idx, linhas, expo = [], {}, [], []
    seen_ex = set()

    def indice(s_lift):
        if s_lift not in idx:
            idx[s_lift] = len(bases)
            bases.append(pari.Mod(pari(s_lift), pol))
        return idx[s_lift]

    for _, gens_out in results:
        for pairs in gens_out:
            ex = {}
            for s_lift, e_ in pairs:
                i_ = indice(s_lift)
                ex[i_] = ex.get(i_, 0) + e_
            ex = {i_: e_ for i_, e_ in ex.items() if e_ != 0}
            key = tuple(sorted(ex.items()))
            if not key or key in seen_ex:
                continue
            seen_ex.add(key)
            linhas.append({i_ for i_, e_ in ex.items() if e_ % 2})
            expo.append(ex)
    log(f"      [S-unidades PARALELO concluido: {len(S)} primos, {len(linhas)} geradores unicos, {len(bases)} bases em {time.time()-t0:.1f}s]", flush=True)
    return bases, linhas, S, expo


def run_prime(p, j=0, suf="_par", max_workers=4, batch_size=6, worker_mb=3000, main_max_gb=8):
    from cypari import pari
    pari.allocatemem(512 * 10**6, main_max_gb * 10**9, silent=True)
    from d2_reduzido import build_D2_reduzido
    from run_32selmer import nivel_K, feixe_theta
    from cones import estrutura_cones
    from emparelha import eps_theta
    from nf_util import alg, reduz_mod_quadrados, tam
    from norma_mod2 import raiz_em, _gens_classe
    from raiz_real import raiz_real
    from conica_biquad import (
        relacoes_F2, resolve_F2, bits, Red, primos_split, sqrt_mod,
        involucoes, ap, desce, corpo_fixo, s_unidades, tira2, produto, reduz_prod,
    )

    T0 = time.time()
    data = build_D2_reduzido(p)
    K_bnf, w_K, out = nivel_K(data)
    eps = eps_theta(data, w_K)
    qs, S0, S1 = feixe_theta(data, out[eps])
    st = estrutura_cones(p, data["di"], S0, S1)
    Om, P8 = st["Om"], st["P8"]
    ks = [k for k in range(4) if k != j]
    k1, k2, k3 = ks
    c1, c2, c3 = st["C"][j][k1], st["C"][j][k2], st["C"][j][k3]
    rotulo = f"{p}_{'p' if eps > 0 else 'm'}_{j}_{k1}{k2}{k3}_bq{suf}"
    arq = os.path.join(PASTA, f"conica_{rotulo}.txt")
    var = str(pari.variable(P8))

    cs = [c1, c2, c3]
    escolha = None
    for sig in involucoes(Om, P8):
        for (ii, jj, kk) in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            D = -cs[jj] / cs[ii]
            Dr = reduz_mod_quadrados(Om, D)[0]
            ds = desce(Om, P8, Dr, sig)
            if ds is not None:
                escolha = (sig, (ii, jj, kk), D, ds[0])
                break
        if escolha:
            break
    assert escolha is not None
    sig, (ii, jj, kk), D, D0O = escolha
    E = -cs[kk] / cs[ii]
    F = corpo_fixo(Om, P8, sig)
    bnfF, iota, inv = F["bnf"], F["iota"], F["inv"]
    D0 = reduz_mod_quadrados(bnfF, inv(D0O))[0]
    D0o = iota(D0)
    T = raiz_em(Om, D / D0o)
    assert T is not None and D0o * T * T == D
    Er, Eq = reduz_mod_quadrados(Om, E)
    sE = raiz_em(Om, Eq)
    assert sE is not None and Er * sE * sE == E
    bO = pari.Mod(pari(var), P8)
    zd = bO - ap(sig, bO, P8)
    delta = inv(zd * zd)
    d3 = reduz_mod_quadrados(bnfF, delta * D0)[0]
    sd3 = raiz_em(Om, iota(d3) / D0o)
    assert sd3 is not None
    print(f"   [conica {rotulo}: papeis={(ii,jj,kk)}; F clgp={bnfF[7][0][1]}; sD0={[int(s) for s in pari.nfeltsign(bnfF, D0)]}]", flush=True)

    def extensao_cached(d, nome, cache_file):
        t0 = time.time()
        eq = pari.rnfequation(bnfF, pari("x^2") - pari.lift(d), 1)
        Praw, a_abs, k_ = eq[0], eq[1], int(eq[2])
        pr = pari.polredbest(Praw, 1)
        P, gen = pr[0], pr[1]
        a_in = pari.subst(pari.lift(a_abs), "x", gen)
        s_in = gen - k_ * a_in
        assert s_in * s_in == pari.subst(pari.lift(d), "a", a_in)
        if os.path.exists(cache_file):
            bnf = pari(f'read("{cache_file.replace(chr(92), "/")}")')
            print(f"   [{nome}: carregado do cache {os.path.basename(cache_file)} em {time.time()-t0:.1f}s; clgp={bnf[7][0][1]}; reg={float(bnf[7][1]):.3g}]", flush=True)
        else:
            bnf = pari.bnfinit(P, 1)
            pari.writebin(cache_file.replace("\\", "/"), bnf)
            print(f"   [{nome}: bnfinit(,1) + writebin em {time.time()-t0:.1f}s; disc={pari.factor(abs(bnf[6][2]))}; clgp={bnf[7][0][1]}; reg={float(bnf[7][1]):.3g}]", flush=True)
        base = [a_in**e for e in range(4)] + [s_in * a_in**e for e in range(4)]
        B = pari.matrix(8, 8, [pari.polcoef(pari.lift(base[c]), r) for r in range(8) for c in range(8)])
        Binv = B**(-1)
        aF = pari.Mod(pari("a"), F["pol"])
        def par(z):
            lv = pari.lift(alg(bnf, z))
            co = Binv * pari.Col([pari.polcoef(lv, r) for r in range(8)])
            return sum(co[e] * aF**e for e in range(4)) + pari.Mod(0, F["pol"]), sum(co[4 + e] * aF**e for e in range(4)) + pari.Mod(0, F["pol"])
        return dict(bnf=bnf, P=P, par=par, cache=cache_file)

    cK2 = os.path.join(PASTA, f"bnf_K2_{p}_cone{j}.bin")
    cK3 = os.path.join(PASTA, f"bnf_K3_{p}_cone{j}.bin")
    K2 = extensao_cached(D0, "K2", cK2)
    K3 = extensao_cached(d3, "K3", cK3)

    one, zero = pari.Mod(1, P8), pari.Mod(0, P8)
    par1 = lambda z: (z, zero)
    par2 = lambda z: (iota(K2["par"](z)[0]), iota(K2["par"](z)[1]))
    par3 = lambda z: (iota(K3["par"](z)[0]), iota(K3["par"](z)[1]) * sd3)
    mul = lambda x, y: (x[0] * y[0] + D0o * x[1] * y[1], x[0] * y[1] + x[1] * y[0])
    nrm = lambda x: x[0] * x[0] - D0o * x[1] * x[1]
    campos = [(Om, par1, None), (K2["bnf"], par2, cK2), (K3["bnf"], par3, cK3)]

    primos = {2, p, p - 2}
    for bnf_ in (Om, K2["bnf"], K3["bnf"], bnfF):
        primos |= _gens_classe(bnf_)

    # Identifica qual dos dois (K2 ou K3) e' o pesado (maior discriminante) para paralelizar
    heavy_idx = 2 if abs(int(K3["bnf"][6][2])) >= abs(int(K2["bnf"][6][2])) else 1
    tentativa = 0
    while True:
        tentativa += 1
        t1 = time.time()
        dados = []
        for idx_c, (bnf_, par_, cfile) in enumerate(campos):
            t3 = time.time()
            if idx_c == heavy_idx:
                cjson = os.path.join(PASTA, f"sunits_K{idx_c+1}_{p}_cone{j}.json")
                bases, linhas, S, expo = s_unidades_paralelo(
                    pari, bnf_, primos, cfile, max_workers=max_workers, batch_size=batch_size, max_mb=worker_mb, cache_json=cjson
                )
            else:
                bases, linhas, S, expo = s_unidades(bnf_, primos)
                print(f"      [S-unidades de corpo {idx_c}: {len(S)} primos, {len(linhas)} geradores, {time.time()-t3:.1f}s]", flush=True)
            dados.append((bases, linhas, S, [par_(b_) for b_ in bases], expo))
        print(f"   [S={sorted(primos)}: geradores={[len(d[1]) for d in dados]}; {time.time()-t1:.1f}s]", flush=True)

        # ---- caracteres em L e em Omega' (identico a conica_biquad.py)
        nG = sum(len(d[1]) for d in dados)
        redD0 = Red(D0o)
        reds = [[(Red(pa[0]), Red(pa[1])) for pa in d[3]] for d in dados]
        redN = [[Red(nrm(pa)) for pa in d[3]] for d in dados[1:]]
        chL = [[0] * len(d[0]) for d in dados]
        chO = [[0] * len(d[0]) for d in dados[1:]]
        listaL, listaO = [], []
        precisaL, precisaO = nG + 60, nG + 2 * len(dados[0][1]) + 160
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
                                if pow(x, (ell - 1) // 2, ell) != 1:
                                    chO[f_][b_] |= bit
                        listaO.append((ell, rho))
                    r = sqrt_mod(d0, ell) if d0 else None
                    if r is None or len(listaL) >= precisaL + 40:
                        continue
                    for rr_ in (r, ell - r):
                        ev = [[(va + rr_ * vb) % ell for (va, vb) in rr] for rr in vals]
                        if any(x == 0 for rr in ev for x in rr):
                            continue
                        bit = 1 << len(listaL)
                        for f_ in range(3):
                            for b_, x in enumerate(ev[f_]):
                                if pow(x, (ell - 1) // 2, ell) != 1:
                                    chL[f_][b_] |= bit
                        listaL.append((ell, rho, rr_))

        gens, vL = [], []
        for f_ in range(3):
            for g_, lin in enumerate(dados[f_][1]):
                v = 0
                for b_ in lin:
                    v ^= chL[f_][b_]
                gens.append((f_, g_))
                vL.append(v)
        ker, _ = relacoes_F2(vL)

        def char_L(pa):
            ra, rb = Red(pa[0]), Red(pa[1])
            v = 0
            for n_, (ell, rho, r_) in enumerate(listaL):
                pots = [pow(rho, e, ell) for e in range(8)]
                val = (ra.val(pots, ell) + r_ * rb.val(pots, ell)) % ell
                if val == 0:
                    raise ZeroDivisionError
                if pow(val, (ell - 1) // 2, ell) != 1:
                    v |= 1 << n_
            return v

        desloc = [0, len(dados[0][1]), len(dados[0][1]) + len(dados[1][1])]
        pivs, triviais = [], []
        for f_ in range(3):
            n_f = len(dados[f_][1])
            kf, pf = relacoes_F2(vL[desloc[f_]:desloc[f_] + n_f])
            pivs.append(pf)
            triviais += [tg << desloc[f_] for tg in kf]
        basesF, linhasF, _, _ = s_unidades(bnfF, primos)
        for lin in linhasF:
            fe = pari.Mod(1, F["pol"])
            for b_ in sorted(lin):
                fe = fe * basesF[b_]
            try:
                cf = char_L((iota(fe), zero))
            except ZeroDivisionError:
                continue
            tg = [resolve_F2(pivs[f_], cf) for f_ in range(3)]
            if any(x is None for x in tg):
                continue
            triviais.append((tg[0] << desloc[0]) ^ (tg[1] << desloc[1]))
            triviais.append((tg[0] << desloc[0]) ^ (tg[2] << desloc[2]))
        _, pt = relacoes_F2(triviais)
        pt = {h: v for h, (v, _) in pt.items()}
        nao_triviais = []
        for tg in ker:
            v = tg
            while v:
                h = v.bit_length() - 1
                if h in pt:
                    v ^= pt[h]
                else:
                    pt[h] = v
                    nao_triviais.append(v)
                    break
        ker = nao_triviais
        print(f"   [nucleo nao trivial: dimensao {len(ker)}; {time.time()-t1:.1f}s]", flush=True)

        def char_O_safe(x):
            """Avalia caracteres em listaO sem abortar: devolve (bitmask, bad_bits)."""
            rx = Red(x)
            v, bad = 0, 0
            for n_, (ell, rho) in enumerate(listaO):
                pots = [pow(rho, e, ell) for e in range(8)]
                try:
                    val = rx.val(pots, ell)
                except ZeroDivisionError:
                    bad |= 1 << n_
                    continue
                if val == 0:
                    bad |= 1 << n_
                    continue
                if pow(val, (ell - 1) // 2, ell) != 1:
                    v |= 1 << n_
            return v, bad

        def raiz_de(tag):
            Ntot = [dict(), dict(), dict()]
            for n_ in bits(tag):
                f_, g_ = gens[n_]
                for b_, e_ in dados[f_][4][g_].items():
                    Ntot[f_][b_] = Ntot[f_].get(b_, 0) + e_
            y, kap = (one, zero), []
            for f_ in range(3):
                bnf_, par_, _ = campos[f_]
                impares = {b_ for b_, e_ in Ntot[f_].items() if e_ % 2}
                h, tau = tira2(bnf_, produto(bnf_, dados[f_][0], impares))
                y = mul(y, par_(h))
                if f_ > 0:
                    mm = {b_ for b_, e_ in Ntot[f_].items() if (e_ // 2) % 2}
                    kap.append(par_(tira2(bnf_, produto(bnf_, dados[f_][0], mm) * tau)[0]))
            ya, yb = y
            n = raiz_real(Om, P8, ya * ya - D0o * yb * yb)
            if n is None:
                return None
            z = None
            for sg in (1, -1):
                c = (ya + sg * n) / 2
                if c == 0:
                    continue
                u1 = raiz_real(Om, P8, c)
                if u1 is not None:
                    z = (u1, yb / (2 * u1))
                    break
            if z is None and yb == 0:
                u2 = raiz_real(Om, P8, ya / D0o)
                if u2 is not None:
                    z = (zero, u2)
            if z is None:
                return None
            assert mul(z, z) == (ya, yb)
            return mul(mul(z, kap[0]), kap[1])

        t1 = time.time()
        raizes = []
        for n_tag, tag in enumerate(ker):
            t2 = time.time()
            z = raiz_de(tag)
            if z is None:
                continue
            raizes.append((tag, z, nrm(z)))
            print(f"      raiz {n_tag+1}/{len(ker)}: tam {max(tam(Om, z[0]), tam(Om, z[1]))}, {time.time()-t2:.1f}s", flush=True)
        print(f"   [{len(raizes)} raizes de Kuroda em {time.time()-t1:.1f}s]", flush=True)

        alvo_raw, bad_mask = char_O_safe(Er)
        vR_raw = []
        for (_, _, n_) in raizes:
            vr_, b_ = char_O_safe(n_)
            vR_raw.append(vr_)
            bad_mask |= b_
        good_mask = ((1 << len(listaO)) - 1) ^ bad_mask
        n_bad = bin(bad_mask).count("1")
        if n_bad:
            print(f"   [char_O: ignorados {n_bad}/{len(listaO)} caracteres auxiliares com divisao por zero (sem descartar S-unidades!)]", flush=True)
        alvo = alvo_raw & good_mask
        vR = [vr_ & good_mask for vr_ in vR_raw]
        cols, quem = [], []
        for f_ in (1, 2):
            for g_, lin in enumerate(dados[f_][1]):
                v = 0
                for b_ in lin:
                    v ^= chO[f_ - 1][b_]
                cols.append(v & good_mask)
                quem.append(("g", f_, g_))
        for n_, v in enumerate(vR):
            cols.append(v)
            quem.append(("r", n_))
        _, piv = relacoes_F2(cols)
        sol = resolve_F2(piv, alvo)
        if sol is None:
            novos = [x for x in (3, 5, 7, 11, 13, 17, 19, 23, 29) if x not in primos][:3]
            print(f"   [sem solucao com este S; acrescento {novos}]", flush=True)
            assert novos and tentativa < 5
            primos |= set(novos)
            continue
        usados = [quem[n_] for n_ in bits(sol)]
        ur = [q_[1] for q_ in usados if q_[0] == "r"]
        print(f"   [solucao mod 2: {len(usados)} geradores ({len(ur)} Kuroda)]", flush=True)
        zc = (one, zero)
        if ur:
            tagc = 0
            for n_ in ur:
                tagc ^= raizes[n_][0]
            zc = raizes[ur[0]][1] if len(ur) == 1 else raiz_de(tagc)
            assert zc is not None
        cz_raw, bad_z = char_O_safe(nrm(zc))
        good_mask2 = good_mask & ~bad_z
        cols2 = [c_ & good_mask2 for c_ in cols[:len(cols) - len(vR)]]
        _, piv2 = relacoes_F2(cols2)
        sol2 = resolve_F2(piv2, (alvo ^ cz_raw) & good_mask2)
        if sol2 is None:
            z = (one, zero)
            for n_ in ur:
                z = mul(z, raizes[n_][1])
            sel = [quem[n_] for n_ in bits(sol) if quem[n_][0] == "g"]
        else:
            z = zc
            sel = [quem[n_] for n_ in bits(sol2)]
        for f_ in (1, 2):
            conj = set()
            for q_ in sel:
                if q_[1] == f_:
                    conj ^= dados[f_][1][q_[2]]
            bnf_, par_, _ = campos[f_]
            z = mul(z, par_(reduz_prod(bnf_, dados[f_][0], conj)))
        s = raiz_real(Om, P8, nrm(z) / Er)
        if s is None:
            primos |= {x for x in (17, 19, 23) if x not in primos}
            continue
        break

    u = [None, None, None]
    u[ii], u[jj], u[kk] = z[0], z[1] / T, s / sE
    assert c1 * u[0] * u[0] + c2 * u[1] * u[1] + c3 * u[2] * u[2] == 0
    open(arq, "w").write("\n".join(str(pari.lift(x)) for x in u) + "\n" + str(P8) + "\n")
    print(f"   [CONICA {rotulo} RESOLVIDA E CONFERIDA EXATAMENTE em {time.time()-T0:.1f}s! tam={max(tam(Om, x) for x in u)} -> {arq}]", flush=True)
    return u


if __name__ == "__main__":
    p = int(sys.argv[1])
    j = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    bsize = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    run_prime(p, j=j, max_workers=workers, batch_size=bsize)
