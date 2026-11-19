# -*- coding: utf-8 -*-
"""Quanto de COR TROCADA e de CONE FALSO PERSISTENTE existe nos dados reais.
(A) rotulos.json (verdade de campo, feita a mao, mas nas corridas de FITA onde havia cones na cena): propostas do detector marcadas FP, cones que ele perdeu (add) e troca de cor
    = proposta FP + add de cor OPOSTA a menos de 25 px.
(B) as 6 corridas de CONE (sem rotulo: SEM verdade de campo): replay do camera.mp4 pelo main.py (horizonte fixo pelo tamanho do cone, horizonte_tamanho.py), cada deteccao levada para o
    referencial do odometro e rastreada entre quadros SEM olhar a cor. Medidas por consistencia:
    - cor inconsistente: deteccoes cuja cor difere da maioria da PROPRIA trilha (um cone fisico lido com duas cores);
    - troca suspeita: o cone esta a < 15 cm da fileira da OUTRA cor e a > 30 cm da fileira da sua (ajuste do quadro, so quadros com as duas fileiras);
    - fora do corredor persistente: trilha com >= 4 deteccoes cujas deteccoes estao a > 30 cm de AMBAS as fileiras em >= 70% dos quadros com ajuste.
    Nao prova que o cone e falso (pode ser um cone verdadeiro de outro corredor): para isso ha as imagens em figuras_chaves/falsos_*.png, para conferir a olho.
Rodar de veiculo_real/analise:  python cones_falsos_reais.py   -> rotulos/cones_falsos_reais.pkl, tabelas, figuras_chaves/falsos_<corrida>.png"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import replay_mapa as RM
import compara_controle as C

AQUI = Path(__file__).resolve().parent
RUNS = ['20261029_234708', '20261029_234823', '20261029_235020', '20261029_235132', '20261029_235321', '20261030_002315']
H = dict(zip(RUNS, (137.5, 140.0, 137.0, 141.0, 138.0, 137.0)))   # horizonte pelo tamanho do cone, inclinacao fixa (horizonte_tamanho.py)
D_OK, D_FORA, RAIO_ASSOC, RAIO_X2, T_MORRE, N_TRILHA, T_TRILHA = 0.15, 0.30, 0.15, 0.03, 1.5, 4, 0.3


def rotulos_stats():
    rot = json.load(open(AQUI / 'rotulos' / 'rotulos.json'))
    man = {q['id']: q for q in json.load(open(AQUI / 'rotulos' / 'manifesto.json'))}
    n_q = n_prop = n_fp = n_add = n_troca = 0
    por_cor = {'verde': [0, 0, 0], 'vermelho': [0, 0, 0]}   # propostas, fp, add
    for i, r in rot.items():
        if not r.get('feito') or r.get('descartado') or i not in man:
            continue
        cones = man[i]['cones']
        if not cones and not r['add']:
            continue
        n_q += 1
        for j, c in enumerate(cones):
            n_prop += 1
            por_cor[c['cor']][0] += 1
            if str(j) in r['fp']:
                n_fp += 1
                por_cor[c['cor']][1] += 1
                if any(a['cor'] != c['cor'] and np.hypot(a['u'] - c['u'], a['v'] - c['v_pe']) < 25 for a in r['add']):
                    n_troca += 1
        for a in r['add']:
            n_add += 1
            por_cor[a['cor']][2] += 1
    return dict(quadros=n_q, propostas=n_prop, fp=n_fp, add=n_add, troca=n_troca, por_cor=por_cor)


def pos_mundo(pose, x, y):
    th, xf, yf = pose
    return xf + np.cos(th) * x - np.sin(th) * y, yf + np.sin(th) * x + np.cos(th) * y


def coleta(run):
    quadros = []

    def gancho(m, img, t, medida):
        cones = m._estado['desenho_cones'][0]
        pose = m._pose_em(t - m.MAPA_ATRASO_CAMERA)
        if pose is None:
            return
        if cones:
            x, y = m.no_chao([c['u'] for c in cones], [c['v_pe'] for c in cones])
        else:
            x = y = np.zeros(0)
        verde = np.array([c['cor'] == 'verde' for c in cones], bool)
        alcance = np.isfinite(x) & (x > 0.2) & (x < m.X_MAX_CONES)
        d_own = np.full(len(x), np.nan)
        d_other = np.full(len(x), np.nan)
        if alcance.sum() >= m.CONE_MIN_PONTOS:
            aj = m.ajusta_corredor(x[alcance], y[alcance], verde[alcance], 0.0, None)
            if aj is not None and aj[0] is not None and aj[1] is not None:   # as duas fileiras
                d_own[alcance] = m._fora_das_fileiras(x[alcance], y[alcance], verde[alcance], aj)
                d_other[alcance] = m._fora_das_fileiras(x[alcance], y[alcance], ~verde[alcance], aj)
        xw, yw = (pos_mundo(pose, x, y) if len(x) else (x, y))
        arco = m._estado['desenho_cones'][1]
        quadros.append(dict(t=t, pose=pose, x=x, y=y, xw=xw, yw=yw, verde=verde, alcance=alcance, d_own=d_own, d_other=d_other, u=np.array([c['u'] for c in cones]),
                            v=np.array([c['v_pe'] for c in cones]), caixa=[(c['u0'], c['v0'], c['largura'], c['altura']) for c in cones], medida=medida,
                            fonte=m._estado.get('fonte_mapa', 0), arco=arco, n_mapa=m._estado.get('n_mapa', np.nan)))
    passos = []

    def gancho_passo(m, fake, t):   # o estado previsto que a direcao() usaria neste ciclo e o esterco de Stanley (com o batente do carro)
        e, psi, _ = m._estado['fita']
        passos.append((t, e, psi, fake.v, float(np.clip(m.stanley(e, psi, fake.v), -m.BATENTE, m.BATENTE)), fake.st, m._estado.get('sem_fita', 0.0)))
    RM.roda(run, True, gancho=gancho, gancho_passo=gancho_passo, LINHA_HORIZONTE=H[run], HORIZONTE_AUTO=False)
    return quadros, np.array(passos)


def trilhas(quadros):
    """Associa as deteccoes (so as ao alcance) entre quadros pelo referencial do odometro, sem olhar a cor. Devolve a lista de trilhas (dict) e, em cada quadro, o id da trilha de cada deteccao."""
    tr, ativos = [], []
    for fi, q in enumerate(quadros):
        q['trilha'] = np.full(len(q['x']), -1)
        ativos = [a for a in ativos if q['t'] - tr[a]['t_fim'] < T_MORRE]
        idx = np.flatnonzero(q['alcance'])
        d = np.full((len(idx), len(ativos)), np.inf)
        for a_i, a in enumerate(ativos):
            for k, j in enumerate(idx):
                dd = np.hypot(q['xw'][j] - tr[a]['xw'], q['yw'][j] - tr[a]['yw'])
                if dd < RAIO_ASSOC + RAIO_X2 * q['x'][j] ** 2:
                    d[k, a_i] = dd
        usada_t, usada_d = set(), set()
        while d.size and np.isfinite(d).any():
            k, a_i = np.unravel_index(np.argmin(d), d.shape)
            d[k, :], d[:, a_i] = np.inf, np.inf
            t_ = ativos[a_i]
            j = idx[k]
            tr[t_]['dets'].append((fi, j))
            tr[t_]['xw'], tr[t_]['yw'], tr[t_]['t_fim'] = q['xw'][j], q['yw'][j], q['t']
            q['trilha'][j] = t_
            usada_d.add(j)
        for j in idx:
            if j not in usada_d:
                tr.append(dict(dets=[(fi, j)], xw=q['xw'][j], yw=q['yw'][j], t_ini=q['t'], t_fim=q['t']))
                ativos.append(len(tr) - 1)
                q['trilha'][j] = len(tr) - 1
    return tr


def analisa(quadros):
    tr = trilhas(quadros)
    conf = [t for t in tr if len(t['dets']) >= N_TRILHA and t['t_fim'] - t['t_ini'] >= T_TRILHA]
    n_det = sum(len(t['dets']) for t in conf)
    minoria = 0
    mistas = []
    for t in conf:
        v = np.array([quadros[f]['verde'][j] for f, j in t['dets']])
        m_ = min(v.sum(), (~v).sum())
        minoria += m_
        if m_ / len(v) >= 0.25:
            mistas.append(t)
    fora = []
    for t in conf:
        dd = np.array([[quadros[f]['d_own'][j], quadros[f]['d_other'][j]] for f, j in t['dets']])
        ok = np.isfinite(dd[:, 0])
        if ok.sum() >= N_TRILHA and np.mean(np.minimum(dd[ok, 0], dd[ok, 1]) > D_FORA) >= 0.70:
            fora.append(t)
    # troca suspeita por deteccao (todas as deteccoes com as duas fileiras no ajuste)
    do, dx = np.concatenate([q['d_own'] for q in quadros]), np.concatenate([q['d_other'] for q in quadros])
    ok = np.isfinite(do)
    ids_fora = {i for i, t in enumerate(tr) if any(t is f for f in fora)}
    n_q_fora = np.mean([any(i in ids_fora for i in q['trilha'][q['alcance']]) for q in quadros]) if quadros else 0.0
    return dict(n_quadros=len(quadros), n_det=int(sum(q['alcance'].sum() for q in quadros)), n_trilhas=len(tr), n_conf=len(conf), n_det_conf=n_det, minoria=int(minoria),
                n_mistas=len(mistas), n_fora=len(fora), n_det_com_fileiras=int(ok.sum()), troca_suspeita=int(np.sum(ok & (dx < D_OK) & (do > D_FORA))),
                fora_det=int(np.sum(ok & (do > D_FORA) & (dx > D_FORA))), frac_quadros_com_fora=float(n_q_fora), trilhas=tr, conf=conf, mistas=mistas, fora=fora)


if __name__ == '__main__':
    r = rotulos_stats()
    pc = r['por_cor']
    print('== (A) rotulos a mao (verdade de campo; quadros de corridas de FITA com cones na cena) ==')
    print(f"{r['quadros']} quadros com cones | {r['propostas']} propostas do detector, {r['fp']} FP ({100 * r['fp'] / max(r['propostas'], 1):.0f}%), {r['add']} cones que ele perdeu (add), "
          f"{r['troca']} trocas de cor (FP + add da cor oposta a < 25 px)")
    for cor, (p, f, a) in pc.items():
        print(f'   {cor:9s} propostas {p:4d}  FP {f:3d} ({100 * f / max(p, 1):4.0f}%)  perdidos {a:3d}')
    res = {}
    print('\n== (B) 6 corridas de cone, sem rotulo: consistencia ==')
    print(f"{'corrida':17s} quadros deteccoes trilhas conf | cor inconsistente: det (%) trilhas mistas | troca suspeita (det, %) | fora persistente: trilhas, quadros afetados")
    for run in RUNS:
        q, passos = coleta(run)
        a = analisa(q)
        res[run] = dict(quadros=q, passos=passos, **a)
        print(f"{run:17s} {a['n_quadros']:5d} {a['n_det']:9d} {a['n_trilhas']:7d} {a['n_conf']:4d} | {a['minoria']:6d} ({100 * a['minoria'] / max(a['n_det_conf'], 1):4.1f}%) {a['n_mistas']:4d} "
              f"| {a['troca_suspeita']:4d} ({100 * a['troca_suspeita'] / max(a['n_det_com_fileiras'], 1):4.1f}% de {a['n_det_com_fileiras']}) | {a['n_fora']:3d}  {100 * a['frac_quadros_com_fora']:4.0f}%", flush=True)
    pickle.dump(res, open(AQUI / 'rotulos' / 'cones_falsos_reais.pkl', 'wb'))
