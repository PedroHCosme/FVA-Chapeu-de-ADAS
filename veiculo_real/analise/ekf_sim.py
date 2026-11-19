# -*- coding: utf-8 -*-
"""Afinacao do EKF em MALHA FECHADA no simulador (main.py inteiro, verdade conhecida), com o ruido de medida REAL das corridas de cones.
Ruido: amostras de ekf_real.pkl (inovacao entre quadros seguidos com pouco movimento, ds < 5 cm, dividida por raiz de 2: duas medidas ruidosas) somadas a medida
(e, psi, c) de cada quadro, mais perda de medida em rajadas (fracao e comprimento como nas corridas reais). Caudas pesadas incluidas (10-27% dos pares a mais de 4 MAD).
Rodar de veiculo_real/analise:  python ekf_sim.py [fase1|fase2|base]   -> rotulos/ekf_<fase>.pkl e tabela
Metrica por configuracao (media de cenarios x sementes): falhas (parou/saiu), |e| verdadeiro RMS, erro RMS da ESTIMATIVA (fita do main vs verdade), v media, NIS mediano, fracao de quadros com ignorada."""
import itertools
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import sim_curva_mapa as S

AQUI = Path(__file__).resolve().parent
CENARIOS = {'R2.5 dir': dict(R=2.5, sentido=-1), 'R1.8 dir': dict(R=1.8, sentido=-1), 'saida torta': dict(R=2.5, sentido=-1, y0=-0.20, th0=np.deg2rad(10)),
            'R2.5 esq': dict(R=2.5, sentido=+1)}
SEMENTES = (0, 1, 2)
GRADE_CEN = ('R2.5 dir', 'R1.8 dir', 'R2.5 esq')   # fases de grade (mais barato): sem a 'saida torta'; sementes 0 e 1
PERDA = (0.35, 5.0)   # fracao de quadros sem medida (real: 18-48%, mediana ~35%) e comprimento medio da rajada, em quadros


def ruido_real():
    s = np.vstack([t['inov'] for t in pickle.load(open(AQUI / 'rotulos' / 'ekf_real.pkl', 'rb')).values()])
    return s[s[:, 1] < 0.05][:, 2:5] / np.sqrt(2.0)


def metricas(r):
    P = r['passo']
    t = P[:, 0]
    k = (t > 2.0) & np.isfinite(P[:, 11]) & np.isfinite(P[:, 8])
    q = r['quadros']
    nis = np.array([x['nis'] for x in q if np.isfinite(x['nis'])])
    return dict(motivo=r['motivo'], t_fim=r['t_fim'], e_rms=float(np.sqrt(np.mean(P[k, 11] ** 2))), e_max=r['e_max'],
                est_e=float(np.sqrt(np.mean((P[k, 8] - P[k, 11]) ** 2))), est_psi=float(np.sqrt(np.nanmean((P[k, 9] - P[k, 12]) ** 2))),
                v=float(P[t > 3, 4].mean()), parado=r['parado_s'], nis=float(np.median(nis)) if len(nis) else np.nan,
                rej=float(np.mean([x['n_rej'] > 0 for x in q])), com_medida=r['com_medida'])


def tarefa(args):
    nome, cen, semente, cfg = args
    r = S.roda({**CENARIOS[cen], **cfg, 'semente': semente})
    return nome, cen, semente, metricas(r)


def resumo(res, nomes):
    linhas = []
    for nome in nomes:
        m = [x[3] for x in res if x[0] == nome]
        ok = [x for x in m if x['motivo'] == 'chegou']
        linhas.append((nome, len(m) - len(ok), len(m), np.mean([x['e_rms'] for x in m]) * 100, np.max([x['e_max'] for x in m]) * 100, np.mean([x['est_e'] for x in m]) * 100,
                       np.degrees(np.mean([x['est_psi'] for x in m])), np.mean([x['v'] for x in m]), np.nanmedian([x['nis'] for x in m]), 100 * np.mean([x['rej'] for x in m])))
    print(f"{'configuracao':44s} falhas | |e| RMS cm | |e| max cm | est. erro e cm | est. erro psi graus | v m/s | NIS med | % quadros c/ ignorada")
    for l in sorted(linhas, key=lambda x: (x[1], x[3])):
        print(f'{l[0]:44s} {l[1]:2d}/{l[2]:2d}   {l[3]:7.1f}    {l[4]:7.0f}     {l[5]:7.1f}        {l[6]:7.1f}          {l[7]:.2f}   {l[8]:6.1f}   {l[9]:5.1f}', flush=True)


def monta(nome, mapa, ekf, q=1.0, r_cones=None, gate=None, n_reinicia=None, ruido=None):
    cfg = dict(mapa=mapa, fuzzy=True, ruido_medida=ruido, perda=PERDA, const_FILTRO_EKF=ekf)
    if ekf:
        if q != 1.0:
            cfg['const_Q_FILTRO'] = tuple(q * np.array((0.02, 0.03, 0.05)))
        if r_cones is not None:
            cfg['const_R_CONES'] = r_cones
        if gate is not None:
            cfg['const_GATE_CHI2'] = gate
        if n_reinicia is not None:
            cfg['const_N_REINICIA'] = n_reinicia
    return nome, cfg


R_ATUAL = (0.08, np.deg2rad(4.0), 0.20)
R_GRADE = {'R atual (8 cm, 4 gr)': R_ATUAL, 'R x2 (16 cm, 8 gr)': (0.16, np.deg2rad(8.0), 0.40), 'R x4 (32 cm, 16 gr)': (0.32, np.deg2rad(16.0), 0.80), 'R /2 (4 cm, 2 gr)': (0.04, np.deg2rad(2.0), 0.10)}


def fase(nome_fase, ruido):
    if nome_fase == 'base':
        grade = [monta('sem EKF, mapa', True, False, ruido=ruido), monta('sem EKF, sem mapa', False, False, ruido=ruido),
                 monta('EKF atual, mapa', True, True, ruido=ruido), monta('EKF atual, sem mapa', False, True, ruido=ruido)]
    elif nome_fase in ('fase1', 'fase1m'):   # R x GATE x Q; fase1 sem mapa (o EKF e o unico filtro), fase1m com mapa; N_REINICIA = 5
        mapa = nome_fase == 'fase1m'
        grade = [monta(f'{rn} | gate {g} | Q x{q}', mapa, True, q, r, g, ruido=ruido)
                 for (rn, r), g, q in itertools.product(R_GRADE.items(), (11.34, 25.0), (1.0, 3.0))]
        grade += [monta('sem EKF', mapa, False, ruido=ruido)]
    else:
        raise SystemExit('fase desconhecida')
    return grade


if __name__ == '__main__':
    nome_fase = sys.argv[1] if len(sys.argv) > 1 else 'base'
    ruido = ruido_real()
    print(f'{len(ruido)} amostras de ruido real; perda de medida {PERDA}')
    grade = fase(nome_fase, ruido)
    cens, sems = (GRADE_CEN, SEMENTES[:2]) if nome_fase.startswith('fase') else (tuple(CENARIOS), SEMENTES)
    tarefas = [(n, c, s, cfg) for n, cfg in grade for c in cens for s in sems]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, tarefas, chunksize=1))
    resumo(res, [n for n, _ in grade])
    pickle.dump(res, open(AQUI / 'rotulos' / f'ekf_{nome_fase}.pkl', 'wb'))
