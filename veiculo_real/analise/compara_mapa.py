# -*- coding: utf-8 -*-
"""Mapa desligado x ligado nas corridas de cones (replay_mapa.roda, malha ABERTA: so compara configuracoes).
Por corrida: % de quadros com medida, quanto do tempo o carro ficaria sem medida (>0,3 s, >1 s = pararia), % de medidas vindas do mapa,
e o salto de e / psi entre medidas seguidas (p90) -- o mapa nao pode trazer salto novo.
Rodar de veiculo_real/analise:  python compara_mapa.py 20261030_002315 20261029_234708 ..."""
import sys

import numpy as np

import replay_mapa as R


def metricas(saida, m):
	t = np.array([q['t'] for q in saida])
	ok = np.array([q['medida'] is not None for q in saida])
	# intervalos sem medida
	tv = t[ok]
	lacunas = np.diff(np.r_[t[0], tv, t[-1]])
	e = np.array([q['medida'][0] for q in saida if q['medida'] is not None])
	psi = np.array([q['medida'][1] for q in saida if q['medida'] is not None])
	return dict(disp=100 * ok.mean(), l03=100 * lacunas[lacunas > 0.3].sum() / (t[-1] - t[0]), l1=100 * lacunas[lacunas > 1.0].sum() / (t[-1] - t[0]),
	            mapa=100 * np.mean([m_ for m_ in (q.get('fonte') for q in saida) if m_ is not None] or [0]) if False else None,
	            de=100 * np.percentile(np.abs(np.diff(e)), 90), dpsi=np.degrees(np.percentile(np.abs(np.diff(psi)), 90)))


print('corrida | mapa | com medida % | tempo em lacunas >0,3 s % | >1 s % | salto p90 e cm | salto p90 psi graus | medidas do mapa %')
for run in sys.argv[1:]:
	for mapa in (False, True):
		saida, m = R.roda(run, mapa)
		r = metricas(saida, m)
		fontes = [q['fonte'] for q in saida if q['medida'] is not None]
		pct = 100 * np.mean(fontes) if fontes and mapa else 0.0
		print(f"{run[-6:]} | {'LIGADO' if mapa else 'off   '} | {r['disp']:4.0f} | {r['l03']:4.0f} | {r['l1']:4.0f} | {r['de']:4.1f} | {r['dpsi']:4.1f} | {pct:4.0f}", flush=True)
