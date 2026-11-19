# -*- coding: utf-8 -*-
"""Replay do main.py em corridas reais gravadas (camera.mp4 + car.csv + lateral.csv), contra os rotulos de analise/rotulos/rotulos.json.
Rodar de veiculo_real/analise:   python replay_video.py [fita|cones] [corrida ...]
O que roda: o processa_quadro / fita_prevista do main.py DO DISCO nos quadros do video (latencia de visao LAT), com a odometria REAL (v do car.csv,
esterco st do lateral.csv). Malha aberta: o carro de mentira anda como o de verdade andou; o que muda entre as configuracoes e so a estimativa.
Metrica nos quadros rotulados:
  fita : distancia em pixels entre a fita estimada (arco e, psi, c projetado na imagem) e a linha central que voce marcou
  cones: erro de e e psi em relacao ao corredor ajustado nos cones que voce rotulou (mesma funcao de ajuste do main.py)
Configuracoes (CONFIGS): chaves do main.py aplicadas por cima do disco.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import compara_controle as C

LAT = 0.08   # s -- do quadro capturado ate a medida chegar ao controle (visao no Pi)
DT = 0.03
ROTULOS = Path(__file__).resolve().parent / 'rotulos'
CONFIGS = {
    'sem filtro': dict(FILTRO_EKF=False, SUPERVISOR='nitido'),
    'EKF': dict(FILTRO_EKF=True, SUPERVISOR='nitido'),
}


def le_corrida(run):
    pasta = C.ROXO / run
    car = np.genfromtxt(pasta / 'car.csv', delimiter=',', names=True)
    lat = np.genfromtxt(pasta / 'lateral.csv', delimiter=',', names=True)
    ts = np.genfromtxt(pasta / 'video_timestamps.csv', delimiter=',', names=True)
    return pasta, car, lat, ts


def modulo(guia, chaves):
    m = C.carrega((C.REAL / 'main.py').read_text(encoding='utf-8'), 'main_replay')
    m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS = guia, False, False
    m.BUSCA_ARCO = m.BUSCA_RE = False
    for k, v in chaves.items():
        setattr(m, k, v)
    m._estado.clear()
    m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
    return m


class CarroDeMentira:
    def __init__(self):
        self.t = self.v = self.st = 0.0


def curva_em_pixels(m, e, psi, c):
    # arco (e, psi, c) no chao x in [0,4; 1,8] m -> pixels (u, v) pela inversa da homografia do proprio main.py
    s, p, k = m._circulo(e, psi, c)
    x = np.linspace(0.4, 1.8, 60)
    y = s + p * x
    for _ in range(6):
        y = s + p * x + k * (x * x + y * y)
    pix = np.linalg.inv(m.H_CHAO) @ np.vstack([x, y, np.ones_like(x)])
    return pix[0] / pix[2], pix[1] / pix[2]


def erro_fita_px(m, estado, polilinha):
    # media |u_estimado - u_rotulado| nas linhas em que as duas curvas existem; nan se nao se sobrepoem
    if estado is None or len(polilinha) < 2:
        return np.nan
    P = np.array(sorted(polilinha, key=lambda q: q[1]), float)
    coef = np.polyfit(P[:, 1], P[:, 0], min(2, len(P) - 1))
    u, v = curva_em_pixels(m, *estado)
    ok = np.isfinite(u) & (v >= P[0, 1] - 10) & (v <= P[-1, 1] + 10) & (v > 0) & (v < 480)
    if ok.sum() < 8:
        return np.nan
    return float(np.mean(np.abs(u[ok] - np.polyval(coef, v[ok]))))


def corredor_dos_rotulos(m, rot, man):
    # (e, psi) do corredor ajustado nos cones rotulados (certos do detector + os que voce adicionou), ou None
    cs = man['cones']
    cones = [c for j, c in enumerate(cs) if str(j) not in rot['fp']] + [dict(cor=a['cor'], u=a['u'], v_pe=a['v']) for a in rot['add']]
    x, y, verde = m._cones_no_chao(cones)
    if len(x) == 0:
        return None
    aj = m.ajusta_corredor(x, y, verde, 0.0, None)
    if aj is None:
        return None
    arco, larg = m._arco_do_meio(aj)
    if larg is not None and not 0.4 < larg < 2.5:
        return None
    e, psi, c = m._no_eixo(*arco)
    return e, psi


def roda_corrida(args):
    import av
    run, guia = args
    pasta, car_log, lat, ts = le_corrida(run)
    manifesto = {m['id']: m for m in json.load(open(ROTULOS / 'manifesto.json', encoding='utf-8'))}
    rotulos = {k: v for k, v in json.load(open(ROTULOS / 'rotulos.json', encoding='utf-8')).items()
               if k.startswith(run + '/') and v['feito'] and not v['descartado']}
    alvo = {}   # indice do quadro do video -> (rotulo, manifesto)
    for k, v in rotulos.items():
        t = float(k.split('/')[1][7:-4])
        i = int(np.argmin(np.abs(ts['t'] - t)))
        if abs(ts['t'][i] - t) < 0.1:
            alvo[i] = (v, manifesto[k])
    mods = {nome: modulo(guia, ch) for nome, ch in CONFIGS.items()}
    gt_mod = mods['sem filtro']
    carros = {nome: CarroDeMentira() for nome in CONFIGS}
    t_fim = min(ts['t'][-1] + 0.5, lat['t'][-1])
    # quadros: so os que importam (rotulados) mais todos para o estado; decodifica tudo em ordem
    frames = []
    for f in av.open(str(pasta / 'camera.mp4')).decode(video=0):
        frames.append(f.to_ndarray(format='bgr24'))
    n = min(len(frames), len(ts['t']))
    saida = {nome: dict(rotulados=[], ciclos=[]) for nome in CONFIGS}
    puro = []   # detector sozinho (sem previsao, sem estado) nos quadros rotulados: (erro, achou)
    m_puro = modulo(guia, {})
    for i, (rot, man) in alvo.items():
        medida = m_puro.mede_guia(frames[i], None)
        m_puro._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
        if guia == 'fita':
            if rot['sem_fita'] or len(rot['fita']) < 2:
                continue
            puro.append((erro_fita_px(m_puro, medida, rot['fita']), medida is not None))
        else:
            gt = corredor_dos_rotulos(m_puro, rot, man)
            if gt is not None:
                puro.append((abs(medida[0] - gt[0]) * 100 if medida else np.nan, medida is not None))
    prox = 0
    pendentes = []
    for t in np.arange(0.0, t_fim, DT):
        v = float(np.interp(t, car_log['t'], car_log['v']))
        st = float(np.interp(t, lat['t'], lat['st']))
        while prox < n and ts['t'][prox] + LAT <= t:
            pendentes.append(prox)
            prox += 1
        for nome, m in mods.items():
            car = carros[nome]
            car.t, car.v, car.st = t, v, st
            medidas = {}
            for i in pendentes:
                medidas[i] = m.processa_quadro(frames[i], float(ts['t'][i]))
            e, psi = m.fita_prevista(car)
            P = m._estado.get('P')
            fator = m._fator_supervisor(car)
            saida[nome]['ciclos'].append((t, v, e, psi, m._estado['fita'][2], float(np.sqrt(P[0, 0])) if P is not None else 0.0, m._estado.get('n_rej', 0),
                                          m._estado.get('nis', 0.0), fator, int(bool(m._fita_perdida(car))), np.degrees(m.stanley(e, psi, v))))
            for i, medida in medidas.items():
                if i in alvo:
                    rot, man = alvo[i]
                    if guia == 'fita':
                        if rot['sem_fita'] or len(rot['fita']) < 2:
                            continue
                        raw = erro_fita_px(m, medida, rot['fita'])
                        est = erro_fita_px(m, m._estado['fita'], rot['fita'])
                    else:
                        gt = corredor_dos_rotulos(m, rot, man)
                        if gt is None:
                            continue
                        raw = abs(medida[0] - gt[0]) * 100 if medida else np.nan   # cm
                        est = abs(m._estado['fita'][0] - gt[0]) * 100
                    saida[nome]['rotulados'].append((i, raw, est, medida is not None))
        pendentes = []
    resultado = {nome: dict(rotulados=np.array(s['rotulados'], float).reshape(-1, 4), ciclos=np.array(s['ciclos'], float).reshape(-1, 11)) for nome, s in saida.items()}
    resultado['_puro'] = np.array(puro, float).reshape(-1, 2)
    return run, resultado


def resumo(resultados, guia):
    unidade, bom, ruim = ('px', 15.0, 40.0) if guia == 'fita' else ('cm', 10.0, 30.0)
    print(f"\n=== {guia}: {len(resultados)} corridas ===")
    p = np.vstack([res['_puro'] for _, res in resultados if len(res['_puro'])])
    ach = p[:, 1] > 0
    print(f"DETECTOR PURO (sem estado nem previsao): {len(p)} quadros rotulados | achou {100*np.mean(ach):.0f}% | entre os achados: mediana {np.nanmedian(p[ach, 0]):.1f} {unidade}, "
          f"< {bom:.0f} {unidade} {100*np.nanmean(p[ach, 0] < bom):.0f}%, > {ruim:.0f} {unidade} {100*np.nanmean(p[ach, 0] > ruim):.0f}%")
    for nome in CONFIGS:
        r = np.vstack([res[nome]['rotulados'] for _, res in resultados if len(res[nome]['rotulados'])])
        cic = np.vstack([res[nome]['ciclos'] for _, res in resultados])
        raw, est, tem = r[:, 1], r[:, 2], r[:, 3] > 0
        v = cic[:, 1]
        lento = v < 0.3
        satur = np.abs(cic[:, 10]) >= 17
        print(f"{nome:11s}: {len(r)} quadros rotulados | MEDIDA: sem medida {100*np.mean(~tem):4.0f}%, mediana {np.nanmedian(raw):5.1f} {unidade}, "
              f"< {bom:.0f} {unidade} {100*np.nanmean(raw[tem] < bom):4.0f}%, > {ruim:.0f} {unidade} {100*np.nanmean(raw[tem] > ruim):4.0f}% | "
              f"ESTADO: mediana {np.nanmedian(est):5.1f}, < {bom:.0f} {100*np.nanmean(est < bom):4.0f}%, > {ruim:.0f} {100*np.nanmean(est > ruim):4.0f}%")
        print(f"{'':11s}  esterco saturado (|Stanley| >= 17 graus): {100*satur.mean():4.1f}% dos ciclos, {100*satur[lento].mean():4.1f}% com v < 0,3 | "
              f"fator fuzzy < {0.1} em {100*np.mean(cic[:, 8] < 0.1):4.1f}% dos ciclos, parada nitida em {100*np.mean(cic[:, 9] > 0):4.1f}%")


if __name__ == '__main__':
    guia = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('fita', 'cones') else 'fita'
    runs = [a for a in sys.argv[1:] if a.startswith('2026')]
    if not runs:
        runs = sorted({k.split('/')[0] for k, v in json.load(open(ROTULOS / 'rotulos.json', encoding='utf-8')).items() if v['feito'] and not v['descartado']})
    with Pool(4) as pool:
        resultados = pool.map(roda_corrida, [(r, guia) for r in runs])
    resumo(resultados, guia)
    import pickle
    pickle.dump(resultados, open(ROTULOS / f'replay_{guia}.pkl', 'wb'))
