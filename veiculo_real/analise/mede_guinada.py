# -*- coding: utf-8 -*-
"""Mede a GUINADA_CAMERA (e o LINHA_HORIZONTE) com o carro PARADO e PARALELO a uma fita amarela reta no chao.
Rodar de veiculo_real/analise:  python mede_guinada.py <pasta com quadro_*.png | pasta da corrida>      (--teste: autoteste sintetico)

Como gravar os quadros (2 minutos, no inicio de cada dia de ensaio):
  1. Fita amarela reta no chao, uns 3 m a frente do carro. O carro PARALELO a ela (nao precisa estar em cima): a regua da roda dianteira
     e da traseira ate a fita tem de dar a mesma distancia, com 3 mm de diferenca no maximo (3 mm em 36 cm de entre-eixos = 0,5 grau).
  2. main.py com V_REF = 0 e GRAVA_QUADROS = True; rode ~15 s e baixe a corrida pela GUI.
  3. python mede_guinada.py <pasta da corrida>
Por que funciona: a fita e paralela ao carro, entao o angulo dela no referencial do CARRO e zero. A visao, supondo a camera reta
(GUINADA_CAMERA = 0), le psi_e = -guinada: camera virada para a esquerda ve a fita apontando para a direita. Nao depende de onde a fita esta
de lado, so do angulo. O horizonte sai da largura da fita na imagem (a mesma conta do HORIZONTE_AUTO).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import analisa as A


def le_png(caminho):
	return (plt.imread(caminho)[..., :3] * 255).astype(np.uint8)[..., ::-1].copy()   # o carro entrega BGR


def mede(imagens, m=None):
	# (guinada [graus], dispersao [graus], horizonte [linha] ou None, quadros com fita) de imagens BGR do carro parado e paralelo a fita
	# a mesma conta do main.py com MEDE_GUINADA = True (mede_guinada_quadro), sobre quadros ja gravados
	if m is None:
		m = A.carrega_main()
	m.H_CHAO = m.homografia_pinhole(0.0)   # mede contra a camera suposta reta
	m._estado.pop('guinada', None)
	for i, img in enumerate(imagens):
		m.mede_guinada_quadro(img, float(i))
	d = np.array(m._estado.get('guinada', []), float)
	if not len(d):
		return None, None, None, 0
	h = d[~np.isnan(d[:, 3]), 3]
	return float(np.median(d[:, 1])), float(np.std(d[:, 1])), (h[-1] if len(h) else None), len(d)


def autoteste():
	# fita reta paralela ao carro, vista por uma camera sintetica virada b graus para a esquerda: mede_guinada tem de devolver b
	import testa_stanley as T
	for b in (0.0, 5.0, -3.0):
		m = T.carrega()
		img = T.render(*T.fita_reta(0.1, np.deg2rad(-b)))   # camera virada +b = o carro (e a fita paralela a ele) giram -b no referencial da camera
		g, _, _, n = mede([img] * 3, m)
		assert n == 3 and abs(g - b) < 0.5, f'guinada {b}: mediu {g}'
		m.GUINADA_CAMERA = b   # com a guinada certa no main.py, a mesma imagem le a fita paralela ao carro
		m.H_CHAO = m.homografia_pinhole()
		psi = np.degrees(m.mede_fita(img, None)[1])
		assert abs(psi) < 0.5, f'guinada {b} configurada: psi {psi:.2f} graus, esperava 0'
	import tempfile, types   # o log que o main.py grava com MEDE_GUINADA (m = a ultima, b = -3)
	with tempfile.TemporaryDirectory() as pasta:
		m._salva_guinada(types.SimpleNamespace(logfile=pasta))
		texto = open(f'{pasta}/guinada.txt').read()
		assert abs(float(texto.split('= ')[1].split()[0]) + 3.0) < 0.5 and np.loadtxt(f'{pasta}/guinada.csv', delimiter=',', skiprows=1).shape == (3, 4), texto
	print('autoteste OK: mede 0, +5 e -3 graus com erro < 0,5 grau; com GUINADA_CAMERA certa a fita paralela le psi ~ 0')


if __name__ == '__main__':
	if len(sys.argv) < 2 or sys.argv[1] == '--teste':
		autoteste()
		sys.exit(0)
	pasta = Path(sys.argv[1])
	arquivos = sorted((pasta / 'quadros' if (pasta / 'quadros').is_dir() else pasta).glob('quadro_*.png'))
	g, dp, h, n = mede(le_png(f) for f in arquivos)
	if g is None:
		print(f'nenhum dos {len(arquivos)} quadros achou a fita: confira se ela esta no campo da camera e bem iluminada')
		sys.exit(1)
	print(f'{n}/{len(arquivos)} quadros com fita | GUINADA_CAMERA = {g:+.1f} graus (dispersao entre quadros {dp:.1f})'
	      + (f' | LINHA_HORIZONTE = {h:.0f}' if h else ' | horizonte: fita curta demais para medir (use o ultimo)'))
	print('Erro de paralelismo do carro entra direto: 3 mm de diferenca entre as rodas = 0,5 grau. Meca duas vezes, tirando e recolocando o carro.')
