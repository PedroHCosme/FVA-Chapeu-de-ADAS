# -*- coding: utf-8 -*-
"""Confere a morfologia e a rotulagem em numpy puro do main.py (o Pi nao tem scipy) contra o scipy.ndimage do PC.
Rodar de veiculo_real/analise:  python testa_morfologia.py
1. mascaras aleatorias (varias densidades, formatos pares e impares, borda): abertura/fechamento e rotulos (4 e 8 vizinhos) identicos
2. quadros reais: detecta_cones do main.py inteiro (numpy) = o mesmo com scipy
"""
import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

import compara_controle as C

AQUI = os.path.dirname(os.path.abspath(__file__))


def main_novo():
	return C.carrega((C.REAL / 'main.py').read_text(encoding='utf-8'), 'main_morfologia')


def teste_aleatorio(m):
	rng = np.random.default_rng(0)
	n = 0
	for h, w in ((37, 50), (64, 61), (120, 200), (1, 9), (9, 1)):
		for dens in (0.05, 0.3, 0.5, 0.7, 0.95):
			mask = rng.random((h, w)) < dens
			mask = ndi.binary_dilation(mask, np.ones((2, 2))) if dens < 0.3 else mask   # manchas, nao so sal
			ref = ndi.binary_closing(ndi.binary_opening(mask, np.ones((2, 2))), np.ones((3, 3)))
			assert np.array_equal(m._limpa_mascara(mask), ref), f'morfologia {h}x{w} dens {dens}'
			for oito in (False, True):
				estr = np.ones((3, 3)) if oito else None
				rot_ref, k = ndi.label(mask, estr)
				rot, objetos = m._rotula(mask, oito=oito)
				assert np.array_equal(rot, rot_ref), f'rotulos {h}x{w} dens {dens} oito={oito}'
				ref_obj = ndi.find_objects(rot_ref)
				assert len(objetos) == k and all(a == b for a, b in zip(objetos, ref_obj)), f'caixas {h}x{w} dens {dens} oito={oito}'
			n += 1
	print(f'1. {n} mascaras aleatorias: abertura+fechamento, rotulos (4 e 8 vizinhos) e caixas identicos ao scipy')


def teste_quadros(m):
	import replay_video as RV
	antigo = C.carrega((C.REAL / 'main.py').read_text(encoding='utf-8').replace('from fva_car import Car', 'from fva_car import Car'), 'main_ref')
	# referencia com scipy: troca as 3 funcoes numpy pelas do scipy no mesmo modulo
	antigo._limpa_mascara = lambda mk: ndi.binary_closing(ndi.binary_opening(mk, np.ones((2, 2))), np.ones((3, 3)))
	def cones_da_mascara_scipy(mascara, cor, linha0):
		rotulos, _ = ndi.label(antigo._limpa_mascara(mascara))
		cones = []
		for i, (ys, xs) in enumerate(ndi.find_objects(rotulos), start=1):
			mancha = rotulos[ys, xs] == i
			limites = [0] + antigo._cortes_entre_cones(mancha) + [mancha.shape[1]]
			for a, b in zip(limites[:-1], limites[1:]):
				cone = antigo._cone_da_mancha(mancha[:, a:b], cor, xs.start + a, ys.start + linha0)
				if cone is not None:
					cones.append(cone)
		return cones
	antigo._cones_da_mascara = cones_da_mascara_scipy
	manifesto = json.load(open(os.path.join(AQUI, 'rotulos', 'manifesto.json'), encoding='utf-8'))
	n = t_novo = t_ant = 0
	for q in manifesto[::3]:
		img = C.carrega_bgr(str(C.ROXO / q['run'] / 'quadros' / q['id'].split('/')[1]))
		t = time.time(); a = m.detecta_cones(img); t_novo += time.time() - t
		t = time.time(); b = antigo.detecta_cones(img); t_ant += time.time() - t
		assert a == b, f"{q['id']}: {len(a)} cones contra {len(b)}"
		n += 1
	print(f'2. {n} quadros reais: detecta_cones identico ao do scipy | tempo medio no PC: numpy {1000 * t_novo / n:.1f} ms, scipy {1000 * t_ant / n:.1f} ms')


if __name__ == '__main__':
	m = main_novo()
	teste_aleatorio(m)
	teste_quadros(m)
	print('OK')
