# -*- coding: utf-8 -*-
"""Cones em situacao NAO otima: espacados, desalinhados, faltando, com vao.  Rodar de veiculo_real/analise:  python cones_dificil.py
Malha fechada sintetica (a mesma de figuras_cones.malha_registrada: o main.py inteiro dirigindo uma bicicleta a 1 m/s), reta e curva R = 4 m,
varias sementes por cenario. Gera ../ensaios_cones/figuras/6_dificil_reta.png e 7_dificil_curva.png e imprime a tabela de metricas.
"""
import os
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LARG = 1.2
SEMENTES = 3
R, XR = 4.0, 3.0
# nome: (passo [m], variacao do passo [fracao], desalinhamento lateral sigma [m], prob. de faltar, vao na fileira vermelha [m] ou None)
CENARIOS = {
	'ideal':               (0.5, 0.0, 0.00, 0.00, None),
	'espacado 1,0 m':      (1.0, 0.0, 0.00, 0.00, None),
	'espacado 2,0 m':      (2.0, 0.0, 0.00, 0.00, None),
	'desalinhado 6 cm':    (0.5, 0.2, 0.06, 0.00, None),
	'faltando 40%':        (0.5, 0.0, 0.00, 0.40, None),
	'tudo junto + vao':    (1.0, 0.3, 0.06, 0.25, (7.0, 9.5)),
}
SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ensaios_cones', 'figuras')
# constantes do main.py trocadas so nestas corridas, por variavel de ambiente (os processos do Pool a herdam): CONES_PESOS="0.3,0.3" CONES_SUFIXO=_prior
_PESOS = os.environ.get('CONES_PESOS')
AJUSTES = dict(zip(('PESO_P', 'PESO_S'), map(float, _PESOS.split(',')))) if _PESOS else {}
SUFIXO = os.environ.get('CONES_SUFIXO', '')


def centro(s, curva):
	# (X, Y, normal esquerda) da linha do meio no comprimento de arco s
	if not curva or s <= XR:
		return s, 0.0, np.array([0.0, 1.0])
	a = (s - XR) / R
	return XR + R * np.sin(a), R - R * np.cos(a), np.array([-np.sin(a), np.cos(a)])


def corredor(passo, var, sigma, falta, vao, curva, semente, comprimento=20.0):
	rng = np.random.default_rng(semente)
	cones = []
	for cor, lado in (('verde', +1), ('vermelho', -1)):
		s = -1.0 + rng.uniform(0, passo)
		while s < comprimento:
			if rng.random() >= falta and not (vao and cor == 'vermelho' and vao[0] <= s <= vao[1]):
				X, Y, n = centro(s, curva)
				d = lado * LARG / 2 + rng.normal(0, sigma)
				cones.append((cor, X + n[0] * d, Y + n[1] * d))
			s += passo * (1.0 + rng.uniform(-var, var))
	return cones


def roda(args):
	import figuras_cones as F
	nome, curva, semente = args
	passo, var, sigma, falta, vao = CENARIOS[nome]
	cones = corredor(passo, var, sigma, falta, vao, curva, semente)
	if curva:
		erro = lambda xf, yf: yf if xf < XR else R - np.hypot(xf - XR, yf - R)
		h = F.malha_registrada(cones, erro, 12.0, ajustes=AJUSTES)
	else:
		h = F.malha_registrada(cones, lambda xf, yf: yf, 14.0, ajustes=AJUSTES)
	P = np.array([[c[1], c[2]] for c in cones])
	toque = np.min(np.hypot(h[:, 1][:, None] - P[:, 0][None], h[:, 2][:, None] - P[:, 1][None]))
	return nome, curva, semente, h, cones, toque


def resumo(h, toque):
	apos = h[:, 0] > 6
	return dict(rms=100 * np.sqrt(np.mean(h[apos, 3] ** 2)), maximo=100 * np.abs(h[apos, 3]).max(), sem=h[:, 5].max(), toque=toque,
	            st=np.mean(np.abs(np.diff(h[:, 4]))))


def figura(resultados, curva, arquivo):
	nomes = list(CENARIOS)
	fig, ax = plt.subplots(3, len(nomes), figsize=(4.0 * len(nomes), 11))
	for j, nome in enumerate(nomes):
		rs = [r for r in resultados if r[0] == nome and r[1] == curva]
		a0, a1, a2 = ax[0, j], ax[1, j], ax[2, j]
		_, _, _, h0, cones0, _ = rs[0]
		for cor, x, y in cones0:
			a0.plot(y, x, 'o', color='#2a9d4b' if cor == 'verde' else '#d1342f', ms=4)
		a0.plot(h0[:, 2], h0[:, 1], color='#1f6fb2', lw=2); a0.plot(h0[0, 2], h0[0, 1], 'k^', ms=8)
		a0.set_aspect('equal'); a0.grid(alpha=.3); a0.set_title(nome, fontsize=11)
		if not curva:
			a0.set_xlim(-1.5, 1.5); a0.set_ylim(-1, 15)
		for _, _, s, h, _, toque in rs:
			a1.plot(h[:, 0], 100 * h[:, 3], lw=1.3, label=f'semente {s}' + ('  TOCOU' if toque < 0.12 else ''))
			a2.plot(h[:, 0], h[:, 4], lw=1)
		a1.axhline(0, color='#777', lw=.8); a1.axvline(6, color='#777', ls=':'); a1.grid(alpha=.3); a1.legend(fontsize=7)
		a1.set_ylim(-45, 45); a1.set_ylabel('erro lateral [cm]' if j == 0 else '')
		a2.axhline(20, color='#777', ls='--'); a2.axhline(-20, color='#777', ls='--'); a2.set_ylim(-25, 25); a2.grid(alpha=.3)
		a2.set_ylabel('direção [graus]' if j == 0 else ''); a2.set_xlabel('t [s]')
		m = [resumo(r[3], r[5]) for r in rs]
		a1.set_title(f"depois de 6 s: RMS {np.mean([x['rms'] for x in m]):.1f} cm, máx {max(x['maximo'] for x in m):.0f} cm\n"
		             f"maior trecho sem medida {max(x['sem'] for x in m):.2f} m (carro freia em 0,6)", fontsize=9)
	fig.suptitle(('Curva R = 4 m' if curva else 'Corredor reto') + f' em condições NÃO ótimas ({"prior da previsão: " + str(AJUSTES) if AJUSTES else "SEM prior"}) — malha fechada sintética, 1 m/s, {SEMENTES} sementes '
	             '(linha 1: mapa da semente 0; linha 2: erro lateral; linha 3: comando de direção)', fontsize=11)
	plt.tight_layout()
	plt.savefig(os.path.join(SAIDA, arquivo), dpi=70)
	plt.close()


if __name__ == '__main__':
	os.makedirs(SAIDA, exist_ok=True)
	tarefas = [(n, c, s) for c in (False, True) for n in CENARIOS for s in range(SEMENTES)]
	with Pool(min(6, os.cpu_count() or 2)) as p:
		resultados = p.map(roda, tarefas)
	for curva in (False, True):
		figura(resultados, curva, ('7_dificil_curva' if curva else '6_dificil_reta') + SUFIXO + '.png')
		print('\n' + ('CURVA R 4 m' if curva else 'RETA') + ' (depois de 6 s; pior de 3 sementes)')
		print(f"{'cenario':20s} {'RMS cm':>7s} {'max cm':>7s} {'sem medida m':>13s} {'dist. min ao cone cm':>21s}")
		for nome in CENARIOS:
			m = [resumo(r[3], r[5]) for r in resultados if r[0] == nome and r[1] == curva]
			print(f"{nome:20s} {max(x['rms'] for x in m):7.1f} {max(x['maximo'] for x in m):7.0f} {max(x['sem'] for x in m):13.2f} {100 * min(x['toque'] for x in m):21.0f}")
