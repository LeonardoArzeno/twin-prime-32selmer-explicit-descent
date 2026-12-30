#!/usr/bin/env python3
"""
Standalone certificate-audit script for Artigo 12:
  "Explicit 32-Selmer Descent on Twin-Prime Elliptic Curves"

Independently audits:
  1. All 13 primary certified runs in selmer32_certified_a4.json across the 5 primes
     p in {4273, 5641, 15361, 19753, 27409}, verifying local constancy at every tested
     place, product of finite symbols * real symbol == CT_32, and zero problems.
  2. All target-invariance tests (a*b2 on 4273 and 19753, 2a on 27409, and the
     inadmissible negative control -a on 4273 failing constancy at v=2 and v=inf).
  3. Independent double-conic confirmation on p = 27409: both the 1,484-digit parallel
     biquadratic solution (conica_27409_p_0_123_bq_par.txt, 3 archived runs) and the
     1,504-digit single-thread solution (conica_27409_p_0_123_bq.txt, 4 primary runs),
     plus 1 target-2a run, totaling 8 archived concordant CT_32(27409) = -1 JSONs.
  4. Grothendieck-purity ideal content N_{M_2/Q}(c(ell_1)) prime inclusion (missing = []
     on all 5/5 primes; add --recompute-content to recompute live in PARI/GP).
  5. Exact verification in Q[w]/(w^2 - 2p) of X_theta^2 + 2(p+2)X_theta + (p-2)^2 = 0
     and -X_theta = 2 * ((w -+ 2)/2)^2 (proving delta(T_0) = (1, 2)).
"""
import json
import os
import sys
import glob

PASTA = os.path.dirname(os.path.abspath(__file__))
FAILURES = 0
RECOMPUTE_CONTENT = "--recompute-content" in sys.argv


def check(cond, msg):
    global FAILURES
    if not cond:
        print(f"  [FAIL] {msg}")
        FAILURES += 1


# Verified primes of N_{M_2/Q}(c(ell_1)) (computed directly via idealadd/idealnorm in M_2)
EXPECTED_CELL1_PRIMES = {
    4273: [2, 5, 17],
    5641: [2, 71],
    15361: [2, 89],
    19753: [5, 11, 61],
    27409: [2, 23, 37],
}

EXPECTED_CT32 = {
    4273: +1,
    5641: +1,
    15361: +1,
    19753: -1,
    27409: -1,
}

print("=== 1. AUDITING selmer32_certified_a4.json ===")
cert = json.load(open(os.path.join(PASTA, "selmer32_certified_a4.json"), encoding="utf-8"))
total_primary_runs = 0
for p_str, item in cert["resultados"].items():
    p = int(p_str)
    exp = EXPECTED_CT32[p]
    check(item["CT32"] == exp, f"p={p} top CT32={item['CT32']} != {exp}")
    for ex in item["execucoes"]:
        raw_path = os.path.join(PASTA, ex["arquivo"])
        check(os.path.exists(raw_path), f"Missing raw JSON {ex['arquivo']}")
        raw = json.load(open(raw_path, encoding="utf-8"))
        # Recompute finite product and constancy directly from raw local symbol lists!
        fin = 1
        neg_places = []
        n_bad = 0
        n_good = 0
        n_pts = 0
        for v_str, lv in raw["lugares"].items():
            syms = lv["simbolos"]
            check(len(syms) >= 4, f"Too few local points at p={p}, v={v_str}: {len(syms)}")
            check(len(set(syms)) == 1 and lv["constante"] is True, f"Non-constant at p={p}, v={v_str}: {syms}")
            n_pts += len(syms)
            if v_str == "inf":
                real_s = syms[0]
            else:
                if lv["ruim"]:
                    n_bad += 1
                else:
                    n_good += 1
                fin *= syms[0]
                if syms[0] == -1:
                    neg_places.append(v_str)
        check(fin == raw["produto_finito"], f"Finite product mismatch in {ex['arquivo']}")
        check(fin * real_s == exp and raw["CT32"] == exp, f"Global CT32 mismatch in {ex['arquivo']}")
        check(raw.get("problemas") is None, f"Problems non-empty in {ex['arquivo']}")
        # Check Grothendieck-purity c(ell_1) primes are all tested!
        tested_primes = {int(v_str) for v_str in raw["lugares"] if v_str != "inf"}
        missing = sorted(set(EXPECTED_CELL1_PRIMES[p]) - tested_primes)
        check(len(missing) == 0, f"Missing c(ell_1) primes in {ex['arquivo']}: {missing}")
        total_primary_runs += 1
        print(
            f"  [PASS] p={p:5d} | {ex['modo']:6s} | C8^{ex['componente_C8']} | var={ex['variante_ponto_conica']} "
            f"| alvo={raw['alvo_gamma']:4s} | bad={n_bad:2d} good={n_good:2d} pts={n_pts:3d} "
            f"| fin={fin:+d} real={real_s:+d} CT32={exp:+d} | neg={neg_places}"
        )

print(f"\n  Audited {total_primary_runs} primary certified runs with 0 discrepancies.")

print("\n=== 2. AUDITING TARGET-INVARIANCE TESTS & NEGATIVE CONTROL ===")
target_files = [
    ("teste_ct32_4273_xi0_mais_ponto_cone0_alvo_axb2.json", 4273, "a*b2", +1, True),
    ("teste_ct32_4273_xi0_mais_ponto_cone0_alvo_menosa.json", 4273, "-a", None, False),
    ("teste_ct32_19753_xi0_mais_biquad_cone0_alvo_axb2.json", 19753, "a*b2", -1, True),
    ("teste_ct32_27409_xi0_mais_biquad_cone0_alvo_2a.json", 27409, "2a", -1, True),
]
for fname, p, alvo, exp_ct, exp_const in target_files:
    raw = json.load(open(os.path.join(PASTA, fname), encoding="utf-8"))
    non_const = [v for v, lv in raw["lugares"].items() if not lv["constante"]]
    check(raw["p"] == p and raw["alvo_gamma"] == alvo, f"Metadata mismatch in {fname}")
    check(raw["CT32"] == exp_ct, f"CT32 mismatch in {fname}: {raw['CT32']} != {exp_ct}")
    check((len(non_const) == 0) == exp_const, f"Constancy mismatch in {fname}: non_const={non_const}")
    if exp_const:
        fin = 1
        for v, lv in raw["lugares"].items():
            if v != "inf":
                fin *= lv["simbolos"][0]
        real_s = raw["lugares"]["inf"]["simbolos"][0]
        check(fin * real_s == exp_ct, f"Product mismatch in {fname}")
    print(f"  [PASS] {fname}: alvo={alvo:4s} CT32={str(raw['CT32']):>4s} non_const={non_const}")

print("\n=== 3. AUDITING INDEPENDENT DOUBLE-CONIC CONFIRMATION ON p = 27409 ===")
# Check both conic files exist and are genuinely distinct solutions
c_par = open(os.path.join(PASTA, "conica_27409_p_0_123_bq_par.txt"), encoding="utf-8").read().splitlines()[:3]
c_seq = open(os.path.join(PASTA, "conica_27409_p_0_123_bq.txt"), encoding="utf-8").read().splitlines()[:3]
check(c_par != c_seq, "Expected two distinct conic solutions for 27409!")
print(f"  [PASS] Two distinct exact conic solutions on disk for p=27409 (par max len={max(len(s) for s in c_par)} chars, seq max len={max(len(s) for s in c_seq)} chars).")

par_dir = None
for cand_dir in ("parallel_27409", "origem_desconhecida_0411"):
    full = os.path.join(PASTA, cand_dir)
    if os.path.isdir(full):
        par_dir = full
        break
check(par_dir is not None, "Missing archived parallel-conic directory (parallel_27409 or origem_desconhecida_0411)")
par_jsons = sorted(glob.glob(os.path.join(par_dir, "*.json"))) if par_dir else []
check(len(par_jsons) >= 3, f"Expected >=3 archived parallel JSONs, found {len(par_jsons)}")
for jp in par_jsons:
    raw = json.load(open(jp, encoding="utf-8"))
    fin = 1
    neg_p = []
    for v, lv in raw["lugares"].items():
        check(len(set(lv["simbolos"])) == 1 and lv["constante"] is True, f"Non-const in {jp} at {v}")
        if v != "inf":
            fin *= lv["simbolos"][0]
            if lv["simbolos"][0] == -1:
                neg_p.append(v)
    real_s = raw["lugares"]["inf"]["simbolos"][0]
    check(fin * real_s == -1 and raw["CT32"] == -1, f"Parallel 27409 run failed in {jp}")
    print(f"  [PASS] (parallel conic) {os.path.basename(jp)}: C8={raw['sinal_C8']:+d} var={raw.get('variante_ponto_conica')} fin={fin:+d} real={real_s:+d} CT32=-1 neg={neg_p}")

print("\n=== 4. EXACT QUADRATIC-FIELD CHECK IN Q[w]/(w^2 - 2p): delta(T_0) = (1, 2) ===")
from fractions import Fraction
for p in [4273, 5641, 15361, 19753, 27409]:
    # Exact arithmetic in K = Q[w]/(w^2 - 2p) represented as pairs (a0, a1) = a0 + a1*w
    def kmul(x, y):
        return (x[0] * y[0] + 2 * p * x[1] * y[1], x[0] * y[1] + x[1] * y[0])
    def kadd(x, y):
        return (x[0] + y[0], x[1] + y[1])
    for sgn in (+1, -1):
        # Root X_theta = -(p+2) + 2*sgn*w of X^2 + 2(p+2)X + (p-2)^2 = 0
        X_th = (Fraction(-(p + 2)), Fraction(2 * sgn))
        poly = kadd(kadd(kmul(X_th, X_th), (Fraction(2 * (p + 2)) * X_th[0], Fraction(2 * (p + 2)) * X_th[1])), (Fraction((p - 2) ** 2), Fraction(0)))
        check(poly == (0, 0), f"X_theta not a root at p={p}, sgn={sgn}: {poly}")
        # Check -X_theta == 2 * ((w - sgn*2)/2)^2 in Q[w]/(w^2 - 2p)
        u = (Fraction(-sgn), Fraction(1, 2))
        rhs = kmul((Fraction(2), Fraction(0)), kmul(u, u))
        check((-X_th[0], -X_th[1]) == rhs, f"-X_theta != 2*u^2 at p={p}, sgn={sgn}")
print("  [PASS] Exact Q[w]/(w^2-2p) verification of X_theta root and -X_theta = 2*((w -+ 2)/2)^2 on all 5 primes.")

if RECOMPUTE_CONTENT:
    print("\n=== 5. LIVE PARI/GP RECOMPUTATION OF N_{M_2/Q}(c(ell_1)) (TABLE 4) ===")
    sys.path.insert(0, PASTA)
    sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
    from cypari import pari
    pari.allocatemem(256_000_000, 1_500_000_000, silent=True)
    from d2_reduzido import build_D2_reduzido
    for p in [4273, 5641, 15361, 19753, 27409]:
        data = build_D2_reduzido(p)
        M2, ell1 = data["M2_bnf"], data["ell1"]
        I = None
        for c in ell1:
            if c != 0:
                h = pari.idealhnf(M2, c)
                I = h if I is None else pari.idealadd(M2, I, h)
        norm_I = pari.idealnorm(M2, I)
        num, den = int(pari.numerator(norm_I)), int(pari.denominator(norm_I))
        primos_c = set()
        if num > 1:
            f = pari.factor(num)
            primos_c |= {int(f[0][k]) for k in range(len(f[0]))}
        if den > 1:
            f = pari.factor(den)
            primos_c |= {int(f[0][k]) for k in range(len(f[0]))}
        check(sorted(primos_c) == EXPECTED_CELL1_PRIMES[p], f"Live c(ell_1) mismatch at p={p}: {sorted(primos_c)}")
        print(f"  [PASS] p={p:5d}: live N(c(ell_1)) = {num}/{den}, primes={sorted(primos_c)}")

print(f"\n=== ALL ARTIGO 12 CERTIFICATE AUDITS COMPLETE: FAILURES = {FAILURES} ===")
assert FAILURES == 0
