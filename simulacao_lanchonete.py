# -*- coding: utf-8 -*-
"""
Simulacao de Eventos Discretos - Fila da Lanchonete do CTC/UFSC
Modelo M/M/c - Comparativo M/M/1 x M/M/2 x M/M/3
Trabalho de Probabilidade e Processos Estocasticos

Parametros estimados em campo (dados consolidados - 153 clientes):
    lambda = 2.565 clientes/min  -> tempo medio entre chegadas ~ 0.39 min
    mu     = 3.206 clientes/min  -> tempo medio de atendimento ~ 0.31 min
    rho    = lambda/mu = 0.800   -> M/M/1 estavel, porem critico
"""

import simpy
import random
import statistics
import math

# ── PARAMETROS ───────────────────────────────────────────────────────────────
LAMBDA    = 2.565        # taxa de chegada  [cli/min]
MU        = 3.206        # taxa de servico por caixa [cli/min]
TEMPO_SIM = 60           # duracao de cada replicacao [min]
N_REPLIC  = 10           # numero de replicacoes independentes
CENARIOS  = [1, 2, 3]   # postos de atendimento (M/M/c)


# ── FORMULAS TEORICAS M/M/c ──────────────────────────────────────────────────
def mmc_teoria(lam, mu, c):
    """Retorna metricas analiticas M/M/c (Erlang-C + Little)."""
    rho = lam / (c * mu)
    if rho >= 1:
        return None

    def fat(n):
        return math.factorial(n)

    # P0: probabilidade de sistema vazio
    soma = sum((lam / mu) ** k / fat(k) for k in range(c))
    soma += (lam / mu) ** c / (fat(c) * (1 - rho))
    P0 = 1.0 / soma

    # Erlang-C: P(novo cliente precisa esperar)
    Pw = (lam / mu) ** c * P0 / (fat(c) * (1 - rho))

    Lq = Pw * rho / (1 - rho)     # numero medio na fila
    Wq = Lq / lam                  # tempo medio de fila  [min]
    Ws = Wq + 1.0 / mu             # tempo medio no sistema [min]
    Ls = lam * Ws                  # numero medio no sistema

    return dict(rho=rho, P0=P0, Pw=Pw, Lq=Lq, Wq=Wq, Ws=Ws, Ls=Ls)


# ── SIMULACAO (uma replicacao) ────────────────────────────────────────────────
class Lanchonete:
    def __init__(self, env, n_caixas):
        self.env = env
        self.caixa = simpy.Resource(env, capacity=n_caixas)
        self.esperas  = []
        self.sistemas = []
        self.n_atendidos = 0

    def atender(self, _):
        yield self.env.timeout(random.expovariate(MU))


def processo_cliente(env, nome, lanch):
    chegada = env.now
    with lanch.caixa.request() as req:
        yield req
        lanch.esperas.append(env.now - chegada)
        yield env.process(lanch.atender(nome))
        lanch.sistemas.append(env.now - chegada)
        lanch.n_atendidos += 1


def gerar_chegadas(env, lanch):
    i = 0
    while True:
        yield env.timeout(random.expovariate(LAMBDA))
        i += 1
        env.process(processo_cliente(env, i, lanch))


def roda_replicacao(n_caixas, seed):
    random.seed(seed)
    env   = simpy.Environment()
    lanch = Lanchonete(env, n_caixas)
    env.process(gerar_chegadas(env, lanch))
    env.run(until=TEMPO_SIM)

    eq, es = lanch.esperas, lanch.sistemas
    wq = statistics.mean(eq) if eq else 0.0
    ws = statistics.mean(es) if es else 0.0
    return dict(
        atendidos = lanch.n_atendidos,
        wq = wq, ws = ws,
        Lq = LAMBDA * wq,
        Ls = LAMBDA * ws,
        rho = LAMBDA / (n_caixas * MU),
    )


# ── INTERVALO DE CONFIANCA 95% ────────────────────────────────────────────────
_T95 = {2:12.706,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,
        8:2.365,9:2.306,10:2.262,11:2.228,12:2.201,13:2.179,
        14:2.160,15:2.145,20:2.086,30:2.042}

def ic95(amostras):
    n = len(amostras)
    if n < 2:
        return 0.0
    try:
        from scipy.stats import t as t_dist
        t_val = t_dist.ppf(0.975, df=n - 1)
    except ImportError:
        t_val = _T95.get(n, 1.960)
    return t_val * statistics.stdev(amostras) / math.sqrt(n)


# ── RELATORIO ─────────────────────────────────────────────────────────────────
def main():
    sep = "=" * 72
    print(sep)
    print("  SIMULACAO M/M/c — FILA DA LANCHONETE DO CTC/UFSC")
    print(f"  lambda={LAMBDA} cli/min | mu={MU} cli/min"
          f" | {N_REPLIC} replicacoes | T={TEMPO_SIM} min")
    print(sep)

    resumo = []
    for c in CENARIOS:
        teoria = mmc_teoria(LAMBDA, MU, c)
        reps   = [roda_replicacao(c, seed=s) for s in range(N_REPLIC)]

        med = lambda k: statistics.mean(r[k] for r in reps)
        ci  = lambda k: ic95([r[k] for r in reps])

        wq_m, wq_e = med("wq"),  ci("wq")
        ws_m, ws_e = med("ws"),  ci("ws")
        Lq_m, Lq_e = med("Lq"), ci("Lq")
        at_m, at_e = med("atendidos"), ci("atendidos")
        rho = reps[0]["rho"]
        est = "SIM" if rho < 1 else "NAO (inviavel)"

        resumo.append(dict(c=c, rho=rho, wq_m=wq_m, wq_e=wq_e,
                           ws_m=ws_m, ws_e=ws_e, Lq_m=Lq_m, Lq_e=Lq_e,
                           at_m=at_m, at_e=at_e, t=teoria))

        print(f"\n>>> M/M/{c} | rho = {rho:.3f} | Estavel? {est}")
        print(f"    Atendidos  (media +/- IC95%)  : {at_m:.1f} +/- {at_e:.1f}")
        wq_teo = f"  | teorico: {teoria['Wq']:.4f} min" if teoria else ""
        ws_teo = f"  | teorico: {teoria['Ws']:.4f} min" if teoria else ""
        Lq_teo = f"  | teorico: {teoria['Lq']:.3f}"     if teoria else ""
        print(f"    Wq (media +/- IC95%)          : {wq_m:.4f} +/- {wq_e:.4f} min{wq_teo}")
        print(f"    Ws (media +/- IC95%)          : {ws_m:.4f} +/- {ws_e:.4f} min{ws_teo}")
        print(f"    Lq (media +/- IC95%)          : {Lq_m:.3f} +/- {Lq_e:.3f} cli{Lq_teo}")
        if teoria:
            print(f"    P(espera) [Erlang-C]          : {teoria['Pw']:.4f}  ({teoria['Pw']*100:.1f}%)")

    # Tabela comparativa
    print(f"\n{sep}")
    print("  TABELA COMPARATIVA — SIMULADO vs TEORICO (M/M/c)")
    print(sep)
    hdr = f"  {'Cenario':<10} {'rho':>6} {'Wq_sim':>10} {'Wq_teo':>10} {'Lq_sim':>8} {'Lq_teo':>8} {'P(esp)':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for d in resumo:
        t = d["t"]
        wq_t = f"{t['Wq']:.4f}" if t else "  N/A  "
        Lq_t = f"{t['Lq']:.3f}" if t else " N/A "
        Pw   = f"{t['Pw']*100:.1f}%" if t else " N/A"
        print(f"  M/M/{d['c']:<7} {d['rho']:>6.3f} {d['wq_m']:>10.4f} {wq_t:>10}"
              f" {d['Lq_m']:>8.3f} {Lq_t:>8} {Pw:>8}")

    print(sep)

    # Erros relativos simulacao vs teoria
    print("\n  ERRO RELATIVO  |Sim - Teo| / Teo")
    print("  " + "-" * 40)
    for d in resumo:
        t = d["t"]
        if not t:
            continue
        err_wq = abs(d["wq_m"] - t["Wq"]) / t["Wq"] * 100 if t["Wq"] > 0 else 0
        err_Lq = abs(d["Lq_m"] - t["Lq"]) / t["Lq"] * 100 if t["Lq"] > 0 else 0
        print(f"  M/M/{d['c']}  Wq: {err_wq:5.1f}%   Lq: {err_Lq:5.1f}%")
    print(sep)


if __name__ == "__main__":
    main()
