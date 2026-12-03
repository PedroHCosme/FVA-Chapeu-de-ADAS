# -*- coding: utf-8 -*-
"""Verificacao da largada pelo ultrassom (SPEC_LARGADA.md), em tres camadas, sem o carro:
  --camada 1  enumeracao limitada de TODAS as sequencias de leituras (seguranca e vivacidade da maquina de estados) + bordas do classifica
  --camada 2  rajadas de leituras invalidas nos sonar.csv reais (tools/experimentos/roxo)
  --camada 3  Monte Carlo com sonar simulado e falhas injetadas + uma corrida de integracao com o main.py
Rodar de veiculo_real/:  ../simulador/.venv/Scripts/python.exe analise/verifica_largada.py --camada 1"""
import argparse
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np

REAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
# o modulo puro direto do arquivo: o pacote fva_car puxaria hardware, e a pasta fva_car no sys.path quebra o carregador do main (analisa.carrega_main)
_spec = importlib.util.spec_from_file_location('largada', REAL / 'fva_car' / 'largada.py')
LG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LG)

EPS = 1e-9
CLASSES = (LG.OBSTACULO, LG.LIVRE, LG.DESCONHECIDO)


# ---------------------------------------------------------------- camada 1
def _inicio(h, c):
    """indice da 1a amostra da sequencia de `c` que termina no fim de h (h[-1] e `c`)."""
    i = len(h) - 1
    while i > 0 and h[i - 1][1] == c:
        i -= 1
    return i


def confere(h, ant, est, k_arm, t_arma, t_conf):
    """Propriedades sobre o HISTORICO h = [(t, classe)], sem usar o codigo do passo. Devolve o indice em que armou (ou None)."""
    t, k, c = h[-1][0], len(h) - 1, h[-1][1]
    assert est.fase >= ant.fase, ('S4: a fase voltou', h)
    assert ant.fase != LG.LARGOU or est.fase == LG.LARGOU, ('S3: saiu de LARGOU', h)
    if all(ci != LG.OBSTACULO for _, ci in h):
        assert est.fase == LG.ESPERA, ('S2: saiu de ESPERA sem nunca ver obstaculo', h)
    if ant.fase == LG.ESPERA:
        dur = t - h[_inicio(h, c)][0] if c == LG.OBSTACULO else -1.0
        if est.fase == LG.ARMADO:
            assert c == LG.OBSTACULO and dur >= t_arma - EPS, ('S1: armou sem T_ARMA de obstaculo', h)
            k_arm = k
        else:
            assert dur < t_arma - EPS, ('L1: deveria ter armado', h)
    elif ant.fase == LG.ARMADO:
        i = _inicio(h, c) if c == LG.LIVRE else None
        dur = t - h[i][0] if c == LG.LIVRE else -1.0
        if est.fase == LG.LARGOU:
            assert c == LG.LIVRE and k_arm is not None and i > k_arm and dur >= t_conf - EPS, ('S1: largou sem T_CONFIRMA de livre depois de armar', h)
        else:
            assert dur < t_conf - EPS, ('L1: deveria ter largado', h)
    return k_arm


def bmc(t_arma, t_conf, dt, rep, prof):
    """Todas as sequencias de `prof` leituras do sonar (3 classes), cada uma repetida `rep` vezes em ciclos de controle de `dt` s. Devolve n de nos."""
    n = 0

    def visita(h, e, k_arm, nivel):
        nonlocal n
        n += 1
        if nivel == prof:
            return
        for c in CLASSES:
            h2, e2, ka = h, e, k_arm
            for _ in range(rep):
                t = round(len(h2) * dt, 9)
                ant, e2 = e2, LG.passo(e2, c, t, t_arma, t_conf)
                h2 = h2 + [(t, c)]
                ka = confere(h2, ant, e2, ka, t_arma, t_conf)
            visita(h2, e2, ka, nivel + 1)
    visita([], LG.INICIO, None, 0)
    return n


def bordas_classifica():
    P = dict(d_obstaculo=0.10, folga=0.10, d_livre=0.40, idade_max=0.2)
    cl = lambda d, v, s, idade=0.0: LG.classifica(d, v, s, idade, **P)   # noqa: E731
    O, L, D = LG.OBSTACULO, LG.LIVRE, LG.DESCONHECIDO
    casos = [(cl(0.10, True, 'DETECTED'), O), (cl(0.199, True, 'DETECTED'), O), (cl(0.201, True, 'DETECTED'), D), (cl(0.399, True, 'DETECTED'), D),
             (cl(0.401, True, 'DETECTED'), L), (cl(4.0, True, 'OUT_OF_RANGE'), L), (cl(4.0, False, 'NO_ECHO'), L), (cl(4.0, False, 'INCOMPLETE_ECHO'), L),
             (cl(4.0, False, 'ECHO_STUCK_HIGH'), D), (cl(4.0, False, 'BELOW_MIN_RANGE'), D), (cl(4.0, False, 'STALE'), D), (cl(4.0, False, 'INIT'), D),
             (cl(4.0, False, 'INVENTADO'), D), (cl(4.0, False, 'DETECTED'), D),          # mistura de tentativas: invalido com status valido
             (cl(0.10, True, 'NO_ECHO'), O), (cl(0.30, True, 'NO_ECHO'), D),              # mistura: distancia valida, status de uma falha
             (cl(0.10, True, 'ECHO_STUCK_HIGH'), D), (cl(4.0, True, 'ECHO_STUCK_HIGH'), D),
             (cl(4.0, False, 'NO_ECHO', 0.199), L), (cl(4.0, False, 'NO_ECHO', 0.201), D), (cl(0.10, True, 'DETECTED', 0.201), D)]
    for k, (obtido, esperado) in enumerate(casos):
        assert obtido == esperado, f'C1 caso {k}: {obtido} != {esperado}'
    assert [LG.codigo_status(s) for s in LG.STATUS + ('INIT', 'X')] == list(range(len(LG.STATUS))) + [7, 7]
    return len(casos)


def dirigida_real(t_arma=1.0, t_conf=0.3, dt=0.1):
    """Parametros reais (nao cabem na enumeracao): 10 OBS (0,9 s) nao armam; o 11o arma; 3 LIVRE nao largam; o 4o larga."""
    e = LG.INICIO
    for i in range(11):
        e = LG.passo(e, LG.OBSTACULO, round(i * dt, 9), t_arma, t_conf)
        assert e.fase == (LG.ARMADO if i == 10 else LG.ESPERA), ('dirigida: armar', i, e)
    for j in range(4):
        e = LG.passo(e, LG.LIVRE, round((11 + j) * dt, 9), t_arma, t_conf)
        assert e.fase == (LG.LARGOU if j == 3 else LG.ARMADO), ('dirigida: largar', j, e)


def camada1():
    t0 = time.time()
    print(f'C1 classifica: {bordas_classifica()} casos de borda ok')
    dirigida_real()
    print('dirigida com T_ARMA 1,0 s e T_CONFIRMA 0,3 s: ok (11 amostras armam, 4 largam)')
    total = 0
    for t_arma in (0.0, 0.2):
        for t_conf in (0.0, 0.1, 0.3):
            for dt, rep, prof in ((0.1, 1, 12), (0.05, 2, 10)):
                n = bmc(t_arma, t_conf, dt, rep, prof)
                total += n
                print(f'  T_ARMA {t_arma:.1f} T_CONFIRMA {t_conf:.1f} | controle {dt} s, leitura repetida {rep}x, {prof} leituras: {n} sequencias, 0 contraexemplos', flush=True)
    print(f'CAMADA 1 OK: S1-S4 e L1 em {total} sequencias ({time.time() - t0:.0f} s)')


# ---------------------------------------------------------------- camada 2
def _janela_estavel(t, alvo, descarta=3.0):
    """True fora dos `descarta` s iniciais de cada janela de alvo constante (a caixa esta sendo posta; o mesmo corte do sonar.py)."""
    ok = np.ones(len(t), bool)
    ini = np.flatnonzero(np.concatenate([[True], alvo[1:] != alvo[:-1]]))
    for i in ini:
        ok &= ~((t >= t[i]) & (t < t[i] + descarta) & (alvo == alvo[i]))
    return ok


def rajadas_invalidas():
    """Duracao [s] de cada rajada de leituras invalidas e o tempo observado [s], em dois grupos: 'caixa' (ensaio do sonar com a caixa PARADA a
    0 < alvo <= 1 m: o caso da largada) e 'geral' (corridas, alvo nan: espaco aberto conta como invalido, entao e pessimista)."""
    import sonar as SN
    raj, tempo, n_logs = {'caixa': [], 'geral': []}, {'caixa': 0.0, 'geral': 0.0}, {'caixa': 0, 'geral': 0}
    for p in sorted((REAL / 'tools' / 'experimentos' / 'roxo').glob('*/sonar.csv')):
        try:
            x = SN.carrega(p)
        except Exception:
            continue
        t, ruim, alvo = x['t'], x['valid'] < 0.5, x['alvo']
        if len(t) < 3:
            continue
        dt = float(np.median(np.diff(t)))
        caixa = np.isfinite(alvo) & (alvo > 0) & (alvo <= 1.0)
        for nome, sel in (('caixa', caixa & _janela_estavel(t, np.nan_to_num(alvo, nan=-1.0))), ('geral', ~np.isfinite(alvo))):
            if not sel.any():
                continue
            n_logs[nome] += 1
            tempo[nome] += float(sel.sum()) * dt
            borda = np.diff(np.concatenate([[0], (ruim & sel).astype(int), [0]]))
            raj[nome] += [float(t[b - 1] - t[a] + dt) for a, b in zip(np.flatnonzero(borda == 1), np.flatnonzero(borda == -1))]
    return {k: np.array(v) for k, v in raj.items()}, tempo, n_logs


def camada2():
    raj, tempo, n_logs = rajadas_invalidas()
    for nome in ('caixa', 'geral'):
        r, T = raj[nome], tempo[nome]
        if T == 0:
            print(f'{nome}: nenhum log')
            continue
        q = np.percentile(r, [50, 95, 100]) if len(r) else [np.nan] * 3
        taxa = ' '.join(f'>={tc:.1f}s {np.sum(r >= tc - 1e-9) / (T / 60):.3f}/min' for tc in (0.2, 0.3, 0.5))
        print(f'{nome}: {n_logs[nome]} logs, {T / 60:.1f} min, {len(r)} rajadas invalidas ({100 * r.sum() / T:.1f}% do tempo) | duracao p50 {q[0]:.2f} p95 {q[1]:.2f} max {q[2]:.2f} s | {taxa}')
    print('LIMITE: os logs nao tem status nem obstaculo a 10 cm; o valid antigo pode ter outra semantica ("sem eco por 0,3 s", comentario do _salva_sonar).')


# ---------------------------------------------------------------- camada 3
P_MAIN = dict(d_obstaculo=0.10, folga=0.10, d_livre=0.40, idade_max=0.2)
T_ARMA, DT_CTL = 1.0, 0.05
# celulas de falha com o obstaculo presente. DECIDEM o T_CONFIRMA: nenhuma, iid1 (limite superior de 95% da camada 2 com a caixa parada: 0 falhas
# em ~300 pings), preso, thread. ROBUSTEZ (relatorio): geral (rajadas das corridas, onde o "sem eco" e quase sempre espaco aberto: pessimista), iid10, iid30
DECIDEM = ('nenhuma', 'iid1', 'preso', 'thread')
FALHAS = DECIDEM + ('geral', 'iid10', 'iid30')


def corrida_mc(falha, t_conf, rng, t_poe, t_tira, t_fim, modelo):
    """Um ensaio simulado. Obstaculo presente em [t_poe, t_tira). Sonar como o driver: tentativa a cada 0,1 s + medida de ate 60 ms, ruido 5 mm,
    falha -> (4,0, False) + status. Controle a cada DT_CTL. Devolve (t em que largou ou None, armou)."""
    e, t_prox, t_tent, leit, armou = LG.INICIO, 0.0, 0.0, ('INIT', 4.0, False), False
    fim_raj = -1.0
    t_para = rng.uniform(t_poe + 1.5, t_tira) if falha == 'thread' and np.isfinite(t_tira) else np.inf
    for k in range(int(t_fim / DT_CTL)):
        t = k * DT_CTL
        if t >= t_prox and t_tent < t_para:          # nova tentativa (com 'thread', a ultima e um NO_ECHO e a thread morre)
            presente = t_poe <= t < t_tira
            if t >= t_para:
                leit = ('NO_ECHO', 4.0, False)
            elif presente and t < fim_raj:
                leit = ('NO_ECHO', 4.0, False)
            elif presente and falha == 'geral' and rng.random() < modelo['taxa'] * 0.1:
                fim_raj = t + float(rng.choice(modelo['rajadas']))
                leit = ('NO_ECHO', 4.0, False)
            elif presente and falha.startswith('iid') and rng.random() < int(falha[3:]) / 100:
                leit = ('NO_ECHO', 4.0, False)
            elif presente and falha == 'preso' and rng.random() < 0.05:
                leit = ('ECHO_STUCK_HIGH', 4.0, False)
            elif presente:
                leit = ('DETECTED', 0.10 + rng.normal(0, 0.005), True)
            else:   # aberto: sem eco, ou um eco longe (cones, parede)
                leit = ('NO_ECHO', 4.0, False) if rng.random() < 0.5 else ('DETECTED', float(rng.uniform(0.5, 4.0)), True)
            t_tent, t_prox = t, t + 0.1 + rng.uniform(0.0, 0.06)   # com 'thread': t_tent >= t_para encerra as tentativas
        status, d, valido = leit
        e = LG.passo(e, LG.classifica(d, valido, status, t - t_tent, **P_MAIN), t, T_ARMA, t_conf)
        armou |= e.fase >= LG.ARMADO
        if e.fase == LG.LARGOU:
            return t, armou
    return None, armou


def camada3(n=2000):
    raj, tempo, _ = rajadas_invalidas()
    modelo = dict(rajadas=raj['geral'], taxa=len(raj['geral']) / max(tempo['geral'], 1e-9))   # rajadas por segundo (das corridas: pessimista)
    print(f'modelo "geral": {modelo["taxa"] * 60:.1f} rajadas/min, duracao p50 {np.median(modelo["rajadas"]):.2f} s | {n} ensaios por celula, retirada em U(2, 30) s')
    rng = np.random.default_rng(2026)
    res = {}
    for t_conf in (0.2, 0.3, 0.5):
        for falha in FALHAS:
            falsas, lat, nao = 0, [], 0
            for _ in range(n):
                t_tira = float(rng.uniform(2.0, 30.0))
                tl, _ = corrida_mc(falha, t_conf, rng, 0.0, t_tira, t_tira + 5.0, modelo)
                if tl is None:
                    nao += 1
                elif tl < t_tira:
                    falsas += 1
                else:
                    lat.append(tl - t_tira)
            lat = np.array(lat) if lat else np.array([np.nan])
            res[t_conf, falha] = falsas / n
            print(f'T_CONFIRMA {t_conf:.1f} {falha:8s}{"*" if falha in DECIDEM else " "}: largada falsa {100 * falsas / n:6.2f}% | nao largou {100 * nao / n:5.2f}% | '
                  f'latencia p50 {np.nanmedian(lat):.2f} max {np.nanmax(lat):.2f} s', flush=True)
    ok = [tc for tc in (0.2, 0.3, 0.5) if all(res[tc, f] < 0.001 for f in DECIDEM)]
    print(f'(*) decidem. Menor T_CONFIRMA com < 0,1% de largada falsa nelas: {min(ok) if ok else "NENHUM"}')
    sem = sum(corrida_mc('nenhuma', 0.3, rng, np.inf, np.inf, 60.0, modelo)[1] for _ in range(200))
    nunca = sum(corrida_mc('iid1', 0.3, rng, 0.0, np.inf, 60.0, modelo)[0] is not None for _ in range(200))
    print(f'bordas: sem obstaculo armou {sem}/200 (esperado 0) | obstaculo nunca retirado (60 s, iid1) largou {nunca}/200 (esperado 0)')
    integracao()


def integracao(t_tira=5.0):
    """O main.py de verdade no simulador (sim_curva_mapa.roda): sonar injetado em _estado pelo gancho; obstaculo ate t_tira."""
    import sim_curva_mapa as S
    log = []

    def gancho(t, m, car, est):
        perto = t < t_tira
        m._estado['sonar'] = (0.10, True) if perto else (4.0, False)
        m._estado['sonar_status'] = ('DETECTED' if perto else 'NO_ECHO', 0.0)
        log.append((t, car.u, est[3], m._estado['largada'].fase if 'largada' in m._estado else -1))
    r = S.roda(dict(semente=0, const_LARGADA_SONAR=True, parada_s=60.0, gancho_passo=gancho, devolve_m=True))
    L = np.array(log, float)
    antes = L[:, 0] < t_tira
    t_larg = L[np.argmax(L[:, 3] == 2), 0] if (L[:, 3] == 2).any() else np.inf
    t_u = L[np.argmax(L[:, 1] > 0), 0] if (L[:, 1] > 0).any() else np.inf
    m = r['m']
    print(f'integracao: u max antes {L[antes, 1].max():+.2f}, v max antes {L[antes, 2].max():.3f} m/s, LARGOU em {t_larg:.2f} s, 1o u > 0 em {t_u:.2f} s, fim: {r["motivo"]}')
    assert (L[antes, 1] <= 0).all() and L[antes, 2].max() < 0.01, 'andou com o obstaculo'
    assert t_tira < t_larg <= t_tira + m.T_CONFIRMA_LARGADA + 0.2 and t_u >= t_larg, 'largada fora da janela'
    assert r['motivo'] == 'chegou', f'nao completou a pista: {r["motivo"]}'
    car = types.SimpleNamespace(t=7.0)
    m._estado.pop('t_largada', None)
    assert m._t_corrida(car) == 0.0
    m._estado['t_largada'] = 5.0
    assert abs(m._t_corrida(car) - 2.0) < 1e-12
    m.LARGADA_SONAR = False
    assert m._t_corrida(car) == 7.0
    log.clear()
    S.roda(dict(semente=0, const_LARGADA_SONAR=True, parada_s=60.0, T_FIM=10.0,
                gancho_passo=lambda t, mm, c, est: (mm._estado.update(sonar=(4.0, False), sonar_status=('NO_ECHO', 0.0)), log.append((t, c.u, est[3], -1)))))
    assert np.array(log)[:, 2].max() == 0.0, 'sem obstaculo o carro andou'
    print('INTEGRACAO OK: parado com obstaculo, larga na janela, completa a pista, TEMPO_CORRIDA conta da largada, sem obstaculo nao anda')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--camada', type=int, choices=(1, 2, 3), required=True)
    a = ap.parse_args()
    {1: camada1, 2: camada2, 3: camada3}[a.camada]()
