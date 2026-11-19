# -*- coding: utf-8 -*-
"""Malha fechada com CAOS NA DETECCAO (cones perdidos, cor trocada, cones extras fixos no mundo; sim_curva_mapa.CAOS) e a pergunta: o corredor deve sair
do QUADRO primeiro e do mapa so de reserva (main.py de sempre), ou do MAPA primeiro (MAPA_PRIMEIRO), e com que corte de x (MAPA_X_MIN)?
Todas com mapa + fuzzy, sem EKF. Rodar de veiculo_real/analise:  python sim_caos.py  -> rotulos/sim_caos.pkl e tabela"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import ekf_sim as E
import sim_curva_mapa as S

CONFIGS = {'quadro primeiro (main de sempre)': dict(const_MAPA_PRIMEIRO=False, const_MAPA_X_MIN=0.2),
           'mapa primeiro, x > 0.2': dict(const_MAPA_PRIMEIRO=True, const_MAPA_X_MIN=0.2),
           'mapa primeiro, x > -0.3': dict(const_MAPA_PRIMEIRO=True, const_MAPA_X_MIN=-0.3)}
NIVEIS = (0, 1, 2, 3)
SEMENTES = (0, 1)


def tarefa(args):
    nome, nivel, cen, sem = args
    r = S.roda({**E.CENARIOS[cen], 'mapa': True, 'fuzzy': True, **CONFIGS[nome], 'caos': S.CAOS[nivel], 'semente': sem})
    m = E.metricas(r)
    m['via_mapa'] = r['via_mapa']
    return nome, nivel, cen, sem, m


if __name__ == '__main__':
    tarefas = [(n, nv, c, s) for n in CONFIGS for nv in NIVEIS for c in E.CENARIOS for s in SEMENTES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(tarefa, tarefas, chunksize=1))
    pickle.dump(res, open(E.AQUI / 'rotulos' / 'sim_caos.pkl', 'wb'))
    print(f"{'config':36s} caos | falhas | |e| RMS cm | |e| max cm | v m/s | % quadros pelo mapa")
    for nv in NIVEIS:
        for n in CONFIGS:
            m = [x[4] for x in res if x[0] == n and x[1] == nv]
            print(f"{n:36s}  {nv}   | {sum(x['motivo'] != 'chegou' for x in m):2d}/{len(m)}  | {100 * np.mean([x['e_rms'] for x in m]):7.1f}    | {100 * np.max([x['e_max'] for x in m]):7.0f}    | {np.mean([x['v'] for x in m]):.2f}  | {100 * np.mean([x['via_mapa'] for x in m]):5.1f}")
