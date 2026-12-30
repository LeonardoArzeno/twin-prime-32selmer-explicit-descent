#!/usr/bin/env python3
"""monta_certificado.py -- junta os resultados ct32_{p}_xi*_{mais|menos}_{modo}_cone*.json em selmer32_certified_a4.json.

Cada execucao de ct32.py grava um JSON com os objetos explicitos (xi, gamma, k, plano tangente, ponto da conica,
polinomio de Omega') e os simbolos locais ponto a ponto. Este script so' organiza; nao calcula nada."""
import os, sys, json, glob, re

PASTA = os.path.dirname(os.path.abspath(__file__))
PRIMOS = [4273, 5641, 15361, 19753, 27409]
PAPEL = {4273: "controle (posto 2)", 5641: "controle (posto 2)", 15361: "controle (posto 2)",
         19753: "alvo", 27409: "alvo"}

saida = {
    "titulo": "Emparelhamento de Cassels-Tate 8x2 em E'_p (32-Selmer de E_p), so' algebra",
    "data": "2026-12-29",
    "curvas": "E_p: y^2 = x(x-2)(x-p); E'_p: Y^2 = X(X^2 + 2(p+2)X + (p-2)^2) = E_p/<(0,0)>; K = Q(sqrt(2p)), w = sqrt(2p)",
    "formula": "CT_32(E_p) = prod_v prod_{u|v} ( q_j(r(y_v)) * w(y_v), gamma )_{Omega'_u},  y_v em C_8^{sinal}(Q_v), "
               "v percorrendo os lugares de Q (inclusive o real), u os lugares de Omega' acima de v",
    "objetos": {
        "D_2": "4-recobrimento de E' que levanta e'_2 (intersecao de duas quadricas, stamminger_C8.build_D2_and_ell1 com d2_reduzido)",
        "C_8": "2-recobrimento de D_2: xi z(y)^2 = ell_1(r(y)), componente dada por 'sinal_C8'",
        "Omega'": "Q(sqrt 2, sqrt p, sqrt(w(dr+w))), grau 8, totalmente real; contem as 4 raizes da quartica do feixe reembutido por |H + T_theta|",
        "q_j": "plano tangente ao cone j do feixe reembutido num ponto u da conica-base (objetos 't_plano', 'conica_u')",
        "w(y)": "quadrica K-racional com k f_K(r(y)) = w(y)^2 em C_8 (objeto 'k')",
        "gamma": "elemento de Omega' com N_{Omega'/K}(gamma) = alvo * quadrado de K; alvo em {a, 2a, a*b2, 2a*b2}, "
                 "a = q*alpha_1^- (componente de e'_1), 2 = componente de delta(T_0), b2 = 2(dr - eps w) (componente de e'_2)",
    },
    "modos": {
        "ponto": "controles de posto 2: o ponto da conica e' a imagem m(P) de um ponto racional P de D_2(Q) (zero conica, zero bnfinit de grau 16)",
        "biquad": "conica resolvida por conica_biquad.py: D desce ao corpo fixo F de grau 4, L = F(sqrt delta, sqrt D0); "
                  "so' bnfinit de grau <= 8 (F, K2 = F(sqrt D0), K3 = F(sqrt(delta D0)), Omega') + raizes de Kuroda por algebra linear mod 2",
    },
    "conferido_por_igualdade_exata": [
        "D_2, ell_1, Q, c_Q (stamminger_C8)", "A^2 - beta_2 B^2 = c Q^2 mod I(D_2); N(X n_xi) = m^2",
        "j(F_theta) = j(E') e ortogonalidade dos vertices dos cones (cones.py)",
        "ponto da conica: c1 u1^2 + c2 u2^2 + c3 u3^2 = 0 em Omega'",
        "N_{Omega'/K}(gamma)/alvo e' quadrado em K",
        "modo 'ponto': P em D_2(Q) e m(P) nos 4 cones",
    ],
    "hipoteses": [
        "definicao de CT por espaco homogeneo e identidade de classes de Brauer como no Lema 3.2 do Artigo 9 (nao decidido la')",
        "pullback Pic^0(D_2) -> Pic^0(C_8) e' multiplicacao por 2",
        "e'_1 = Cor_{K/Q}(chi_a (x) T_theta), com theta casado pela resolvente de Ferrari (emparelha.eps_theta)",
        "avaliacao da corestricao nos pontos de C_8(Q_v); somar e'_2 ou a torcao a e'_1 nao muda <C_8, .>",
        "lugares ruins (derivacao minha, nao provada formalmente): fora de 2, p, q, dos primos do modelo de D_2 e dos primos de gamma, "
        "o invariante local e' a constante (valorizacao vertical de g) x (classe de gamma); a valorizacao vertical de "
        "g = q_j(x(y)) w(y) e' w(q_j mod I(D_2)) + (u(k) + w(f_K mod I(D_2)))/2, porque ell_1(r(y)) = xi z(y)^2 vale exatamente "
        "(conferido em t_rforms.py) e x(y) e' quadratico em y. Hipoteses desse argumento: boa reducao de C_8 -> D_2 fora de 2pq; "
        "fibra de D_2 mod v integra e nao contida no zero comum dos 4 conjugados de ell_1. Por isso entram na lista os primos de "
        "N(gamma), N(k), N(xi), dr*di, dos conteudos de q_j e f_K modulo I(D_2), dos divisores elementares de [F_2 G_2], de disc(Omega'), "
        "c_Q, a_xi, x_bc; os primos de det M_ell, N(t0), N(X) sao testados tambem, mas pelo argumento nao seriam necessarios "
        "(um cofator nao fatorado de det M_ell fica registrado e nao e' testado).",
        "alem dos ruins, o simbolo e' medido em todos os primos < 100 (controle: deve dar +1)",
        "em cada lugar o simbolo e' medido em varios pontos locais (amostra); constancia medida, nao provada. "
        "Controle negativo (arquivos teste_ct32_4273_*): com alvos nao admissiveis (-a, -a*b2) a constancia falha em v = 2 e no lugar real",
    ],
    "como_reproduzir": [
        "python ct32.py <p> 0 1 ponto 0      (controles de posto 2)",
        "python conica_biquad.py <p> 0        (resolve e grava conica_<p>_p_0_123_bq.txt)",
        "python ct32.py <p> 0 1 biquad 0      (usa a conica gravada, conferindo-a por igualdade exata)",
        "python monta_certificado.py",
        "Python com cypari: C:\\Users\\Leo\\.copilot\\session-state\\cec332e1-9173-4fe3-8887-391c4ed2124a\\files\\pari_venv\\Scripts\\python.exe",
    ],
    "resultados": {},
}

for p in PRIMOS:
    execs = []
    for arq in sorted(glob.glob(os.path.join(PASTA, f"ct32_{p}_xi*_*_cone*.json"))):
        d = json.load(open(arq, encoding="utf-8"))
        lug = d["lugares"]
        resumo = {v: (x["simbolos"][0] if x["simbolos"] and x["constante"] else None) for v, x in lug.items()}
        execs.append({
            "arquivo": os.path.basename(arq), "modo": d.get("modo"), "CT32": d.get("CT32"),
            "componente_C8": "+" if d.get("sinal_C8", 1) > 0 else "-",
            "variante_ponto_conica": d.get("variante_ponto_conica") or 0,
            "lugar_real": (lug["inf"]["simbolos"][0] if lug["inf"]["simbolos"] and lug["inf"]["constante"] else None),
            "pontos_locais_avaliados": sum(len(x["simbolos"]) for x in lug.values()),
            "produto_finito": d.get("produto_finito"), "problemas": d.get("problemas"),
            "todos_os_lugares_constantes": all(x["constante"] and len(x["simbolos"]) > 0 for x in lug.values()),
            "lugares_ruins": [v for v, x in lug.items() if x.get("ruim")],
            "lugares_bons_de_controle": [v for v, x in lug.items() if not x.get("ruim")],
            "lugares_com_simbolo_menos_1": [v for v, s in resumo.items() if s == -1],
            "cofatores_nao_fatorados": d.get("cofatores_nao_fatorados"),
            "alvo_gamma": d.get("alvo_gamma"), "tempo_s": d.get("tempo_s"),
            "detalhe": d,
        })
    vals = {e["CT32"] for e in execs}
    saida["resultados"][str(p)] = {
        "papel": PAPEL[p],
        "CT32": (vals.pop() if len(vals) == 1 else None) if execs else None,
        "execucoes_concordam": len({e["CT32"] for e in execs}) <= 1,
        "numero_de_execucoes": len(execs),
        "execucoes": execs,
    }

# testes de alvo (classes admissiveis alternativas e controle negativo); nao entram no valor certificado
saida["testes_de_alvo"] = []
for arq_t in sorted(glob.glob(os.path.join(PASTA, "teste_ct32_*.json"))):
    d = json.load(open(arq_t, encoding="utf-8"))
    lug = d["lugares"]
    saida["testes_de_alvo"].append({
        "arquivo": os.path.basename(arq_t), "p": d["p"], "alvo_gamma": d.get("alvo_gamma"), "CT32": d.get("CT32"),
        "produto_finito": d.get("produto_finito"),
        "lugares_nao_constantes": {v: x["simbolos"] for v, x in lug.items() if not x["constante"]},
        "numero_de_lugares": len(lug)})

arq = os.path.join(PASTA, "selmer32_certified_a4.json")
json.dump(saida, open(arq, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for p in PRIMOS:
    r = saida["resultados"][str(p)]
    print(f"p = {p:>5} ({r['papel']}): CT_32 = {r['CT32']}; execucoes: " +
          "; ".join(f"{e['modo']}/C8{e['componente_C8']}/var{e['variante_ponto_conica']} -> {e['CT32']} (const: {e['todos_os_lugares_constantes']})" for e in r["execucoes"]))
for t in saida["testes_de_alvo"]:
    print(f"   teste p = {t['p']}, alvo {t['alvo_gamma']}: CT_32 = {t['CT32']}; nao constantes em {list(t['lugares_nao_constantes'])}")
print("->", arq)
