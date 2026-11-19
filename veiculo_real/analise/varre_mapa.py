# -*- coding: utf-8 -*-
"""Quanto a pose (rumo e atraso da camera) bate com os cones fixos? Passa as corridas de cones pelo mapa e mede, a cada cone casado, a distancia
ate o cone do mapa (replay_mapa.roda). Menor = a pose deixa os cones no mesmo lugar. Varia o atraso da camera, a escala do rumo e a fonte do rumo.
Rodar de veiculo_real/analise:  python varre_mapa.py 20261030_002315 20261029_234708 ..."""
import sys

import numpy as np

import replay_mapa as R

corridas = sys.argv[1:]
VARIANTES = [('giroscopio, atraso 0,2', dict()),
             ('giroscopio, atraso 0,0', dict(MAPA_ATRASO_CAMERA=0.0)),
             ('giroscopio, atraso 0,1', dict(MAPA_ATRASO_CAMERA=0.1)),
             ('giroscopio, atraso 0,3', dict(MAPA_ATRASO_CAMERA=0.3)),
             ('giroscopio, atraso 0,4', dict(MAPA_ATRASO_CAMERA=0.4)),
             ('giroscopio x0,85, atraso 0,2', dict(escala_giro=0.85)),
             ('giroscopio x1,15, atraso 0,2', dict(escala_giro=1.15)),
             ('modelo cinematico, atraso 0,2', dict(giro='modelo')),
             ('modelo cinematico, atraso 0,4', dict(giro='modelo', MAPA_ATRASO_CAMERA=0.4))]
print('variante | casados | mediana cm | media cm | <10 cm % | cones no mapa (mediana) | medida no quadro %')
for nome, kw in VARIANTES:
	res, n_tot, med = [], [], []
	for run in corridas:
		saida, _ = R.roda(run, True, **kw)
		for q in saida:
			res += q['residuos']
			n_tot.append(q['n_total'])
			med.append(q['medida'] is not None)
	res = 100 * np.array(res)
	print(f'{nome:32s} | {len(res):5d} | {np.median(res):5.1f} | {res.mean():5.1f} | {100 * np.mean(res < 10):4.0f} | {np.median(n_tot):4.0f} | {100 * np.mean(med):4.0f}', flush=True)
