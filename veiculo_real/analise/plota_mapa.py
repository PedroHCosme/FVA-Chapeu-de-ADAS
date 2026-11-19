# -*- coding: utf-8 -*-
"""O mapa de cones em instantes escolhidos de uma corrida (replay_mapa.roda), no referencial do eixo dianteiro (x para a frente, y para a esquerda).
Quadrado = cone do mapa (cor = cor do cone, tamanho = peso, borda preta = faltas > 0); circulo = cones vistos neste quadro.
Rodar de veiculo_real/analise:  python plota_mapa.py 20261030_002315 12.6 13.9 14.5 15.2 [saida.png] [ATRASO]"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import replay_mapa as R

run = sys.argv[1]
tempos = [float(x) for x in sys.argv[2:] if x.replace('.', '', 1).replace('-', '', 1).isdigit()]
sai = next((a for a in sys.argv[2:] if a.endswith('.png')), os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figuras_chaves', '8_mapa.png'))
atraso = next((float(a[1:]) for a in sys.argv[2:] if a.startswith('A')), None)
chaves = {} if atraso is None else dict(MAPA_ATRASO_CAMERA=atraso)
saida, m = R.roda(run, True, 0.0, tempos[-1] + 0.3, guarda_mapa=True, **chaves)   # sempre desde o inicio: o estado do mapa depende de todo o passado
fig, ax = plt.subplots(1, len(tempos), figsize=(4.2 * len(tempos), 5.2), sharey=True)
for a, t in zip(np.atleast_1d(ax), tempos):
	q = min(saida, key=lambda q: abs(q['t'] - t))
	mapa, pose = q['mapa'], q['pose']
	xm, ym = m._mapa_no_carro(mapa, pose)
	cor = np.where(mapa[:, 2] > 0.5, 'tab:green', 'tab:red')
	a.scatter(ym, xm, s=30 + 40 * mapa[:, 3], c=cor, marker='s', edgecolors=np.where(mapa[:, 4] > 0, 'k', 'none'), alpha=.7)
	a.plot(0, 0, 'k^', ms=10)
	a.set_xlim(2.0, -2.0); a.set_ylim(-0.5, 5.5); a.set_aspect('equal'); a.grid(alpha=.3)
	med = '' if q['medida'] is None else f"e {100 * q['medida'][0]:+.0f} cm psi {np.degrees(q['medida'][1]):+.0f}"
	a.set_title(f"t {q['t']:.1f} s | {len(mapa)} no mapa, {q['n_quadro']} no quadro\n{med}{q['motivo'] or ''}", fontsize=8)
	a.set_xlabel('y [m] (esquerda a esquerda)')
plt.tight_layout()
plt.savefig(sai, dpi=70)
print(sai)
