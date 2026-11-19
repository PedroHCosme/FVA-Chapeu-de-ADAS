# -*- coding: utf-8 -*-
"""Figuras do desempenho do GUIA = 'cones'.  Rodar de veiculo_real/analise:  python figuras_cones.py
Gera em ../ensaios_cones/figuras/ : 1_pipeline.png, 2_malha_fechada.png, 3_erro_estatico.png, 4_carro_real.png, 5_quadros_reais.png
Tudo usa o mesmo mede_cones / processa_quadro / direcao do main.py (via testa_cones.carrega)."""
import glob
import os
import types

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import testa_cones as TC
import testa_stanley as T
from cones_reais import carrega_bgr

AQUI = os.path.dirname(os.path.abspath(__file__))
SAIDA = os.path.join(AQUI, '..', 'ensaios_cones', 'figuras')
EXP = os.path.join(AQUI, '..', 'tools', 'experimentos', 'roxo')
os.makedirs(SAIDA, exist_ok=True)
VERDE, VERMELHO, AZUL, CINZA = '#2a9d4b', '#d1342f', '#1f6fb2', '#777777'


def linha_fileira(m, s, p, k, xs):
	y = s + p * xs + k * xs ** 2
	return y + k * (y ** 2)   # 1 correcao do termo k*y^2 (arco y = s + p x + k(x^2+y^2))


def fig_pipeline(quadros):
	m = TC.carrega()
	fig, ax = plt.subplots(len(quadros), 4, figsize=(19, 4.3 * len(quadros)))
	ax = np.atleast_2d(ax)
	for linha, (nome, titulo) in enumerate(quadros):
		img = carrega_bgr(nome)
		m._estado.clear()
		medida = m.mede_cones(img, None)
		cones, arco = m._estado['desenho_cones']
		l0, l1 = m.CONE_LINHAS
		verm, verde = m.mascaras_cones(img[l0:l1])
		verm, verde = m._limpa_mascara(verm), m._limpa_mascara(verde)
		mapa = np.full(img.shape, 40, np.uint8)
		mapa[l0:l1][verm] = (230, 50, 40)
		mapa[l0:l1][verde] = (40, 200, 80)
		vis = img[..., ::-1].copy()
		m._desenha_cones(vis, cones, None, [])
		x, y, esq = m._cones_no_chao(cones)

		ax[linha, 0].imshow(img[..., ::-1]); ax[linha, 0].set_title(f'{titulo}\n1. quadro da câmera')
		ax[linha, 1].imshow(mapa); ax[linha, 1].set_title('2. máscaras em Lab (a* > 0 vermelho, a* < 0 verde)')
		ax[linha, 2].imshow(vis); ax[linha, 2].set_title(f'3. detecção: {len(cones)} cones, {len(x)} ao alcance (≤ 5 m)')
		for a in ax[linha, :3]:
			a.axis('off')
		a = ax[linha, 3]
		a.scatter(y[esq], x[esq], c=VERDE, s=60, label='cone verde'); a.scatter(y[~esq], x[~esq], c=VERMELHO, s=60, label='cone vermelho')
		xs = np.linspace(0.2, 5.0, 80)
		ajuste = m.ajusta_corredor(x, y, esq, 0.0) if len(x) else None
		if ajuste is not None:
			sv, sr, p, k = ajuste
			for s, cor in ((sv, VERDE), (sr, VERMELHO)):
				if s is not None:
					a.plot(linha_fileira(m, s, p, k, xs), xs, color=cor, lw=1.2, alpha=.7)
		if arco is not None:
			a.plot(linha_fileira(m, *arco, xs), xs, color='m', lw=2.5, label='centro do corredor')
		a.plot([0, 0], [0, 5], color='k', lw=1, ls='--', label='eixo do carro')
		a.plot(0, 0, 'ks', ms=9)
		a.set_xlim(2, -2); a.set_ylim(-0.2, 5.2); a.set_aspect('equal'); a.grid(alpha=.3)
		a.set_xlabel('y [m] (esquerda ←)'); a.set_ylabel('x [m] (frente)')
		a.set_title('4. mapa no chão' + ('' if medida is None else f"\ne = {100 * medida[0]:+.0f} cm   ψe = {np.degrees(medida[1]):+.0f}°") + ('  SEM MEDIDA' if medida is None else ''))
		a.legend(loc='lower left', fontsize=8)
	plt.tight_layout()
	plt.savefig(os.path.join(SAIDA, '1_pipeline.png'), dpi=75)
	plt.close()


def malha_registrada(cones, erro_do_centro, T_TOTAL, DT=0.02, TAU_SERVO=0.10, v=1.0, y0=-0.2, th0=np.deg2rad(10), FPS=15, ajustes=None, v_lido=None):
	m = TC.carrega()   # v_lido: velocidade que o controlador le (default = a verdadeira); para testar encoder errado
	for nome, valor in (ajustes or {}).items():   # ex.: {'PESO_P': 0.3}: troca constantes do main.py so nesta corrida
		setattr(m, nome, valor)
	m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
	car = types.SimpleNamespace(t=0.0, v=v if v_lido is None else v_lido, st=0.0)
	x, y, th, st, quadro, h = 0.0, y0, th0, 0.0, None, []
	passo = max(int(round(1.0 / (FPS * DT))), 1)
	for k in range(int(T_TOTAL / DT)):
		car.t = k * DT
		xf, yf = x + T.L * np.cos(th), y + T.L * np.sin(th)
		if k % passo == 0:
			if quadro is not None:
				m.processa_quadro(*quadro)
			quadro = (TC.renderiza(cones, xf, yf, th), car.t)
		car.st = float(np.clip(m.direcao(car), -0.349, 0.349))
		st += DT / TAU_SERVO * (car.st - st)
		x, y, th = x + v * np.cos(th) * DT, y + v * np.sin(th) * DT, th + v / T.L * np.tan(st) * DT
		xf, yf = x + T.L * np.cos(th), y + T.L * np.sin(th)
		h.append((car.t, xf, yf, erro_do_centro(xf, yf), np.degrees(car.st), m._estado.get('sem_fita', 0.0)))
	return np.array(h)


def fig_malha_fechada():
	R, xr = 4.0, 3.0
	casos = [
		('Corredor reto (30 m)', TC.corredor_reto(), lambda xf, yf: yf, 12.0),
		('Curva R = 4 m (centro do corredor)', TC.corredor_em_curva(R, xr), lambda xf, yf: yf if xf < xr else R - np.hypot(xf - xr, yf - R), 12.0),
	]
	fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), gridspec_kw={'width_ratios': [1.2, 1, 1]})
	for i, (titulo, cones, erro, tt) in enumerate(casos):
		h = malha_registrada(cones, erro, tt)
		a = ax[i, 0]
		for cor, x, y in cones:
			if x < h[:, 1].max() + 2:
				a.plot(y, x, 'o', color=VERDE if cor == 'verde' else VERMELHO, ms=4)
		a.plot(h[:, 2], h[:, 1], color=AZUL, lw=2, label='trajetória do eixo dianteiro')
		a.plot(h[0, 2], h[0, 1], 'k^', ms=10, label='partida (−20 cm, 10° torto)')
		a.set_aspect('equal'); a.grid(alpha=.3); a.set_title(titulo); a.set_xlabel('y [m]'); a.set_ylabel('x [m]')
		a.legend(fontsize=8, loc='lower right')
		ax[i, 1].plot(h[:, 0], 100 * h[:, 3], color=AZUL)
		ax[i, 1].axhline(0, color=CINZA, lw=.8); ax[i, 1].axvline(6, color=CINZA, ls=':')
		ax[i, 1].set_title(f"erro lateral ao centro   (depois de 6 s: |e| ≤ {100 * np.abs(h[h[:, 0] > 6, 3]).max():.1f} cm)")
		ax[i, 1].set_xlabel('t [s]'); ax[i, 1].set_ylabel('cm'); ax[i, 1].grid(alpha=.3)
		ax[i, 2].plot(h[:, 0], h[:, 4], color='#c77700'); ax[i, 2].axhline(20, color=CINZA, ls='--'); ax[i, 2].axhline(-20, color=CINZA, ls='--')
		ax[i, 2].set_title('comando de direção (batente ±20°)'); ax[i, 2].set_xlabel('t [s]'); ax[i, 2].set_ylabel('graus'); ax[i, 2].grid(alpha=.3)
	fig.suptitle('Malha fechada SINTÉTICA: o main.py inteiro (visão de cones + Stanley) dirigindo uma bicicleta, 1 m/s, câmera 15 Hz com 1 quadro de atraso', fontsize=11)
	plt.tight_layout()
	plt.savefig(os.path.join(SAIDA, '2_malha_fechada.png'), dpi=75)
	plt.close()


def fig_erro_estatico():
	m = TC.carrega()
	cones = TC.corredor_reto()
	ys, ths = np.linspace(-0.35, 0.35, 8), np.deg2rad(np.linspace(-20, 20, 9))
	ee, ep = np.full((len(ths), len(ys)), np.nan), np.full((len(ths), len(ys)), np.nan)
	for i, th in enumerate(ths):
		for j, y in enumerate(ys):
			m._estado.clear()
			r = m.mede_cones(TC.renderiza(cones, 0.0, y, th), None)
			if r is not None:
				ee[i, j] = 100 * (r[0] - (-y / np.cos(th))); ep[i, j] = np.degrees(r[1] - (-th))
	fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
	for a, z, tit, lim in ((ax[0], ee, 'erro de e [cm]', 6), (ax[1], ep, 'erro de ψe [graus]', 4)):
		im = a.imshow(z, origin='lower', aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, extent=[100 * ys[0], 100 * ys[-1], np.degrees(ths[0]), np.degrees(ths[-1])])
		a.set_xlabel('posição lateral do carro [cm]'); a.set_ylabel('ângulo do carro [graus]'); a.set_title(tit); plt.colorbar(im, ax=a)
		a.text(0.02, 0.03, f'pior |erro| = {np.nanmax(np.abs(z)):.1f}   (células cinza = sem medida: {int(np.isnan(z).sum())})', transform=a.transAxes, fontsize=9, bbox=dict(fc='w', alpha=.8))
	fig.suptitle('Erro ESTÁTICO da leitura (sintético, corredor reto, 1 quadro): carro em várias posições e ângulos', fontsize=11)
	plt.tight_layout()
	plt.savefig(os.path.join(SAIDA, '3_erro_estatico.png'), dpi=75)
	plt.close()


def fig_carro_real(pasta, titulo):
	lat = np.loadtxt(os.path.join(pasta, 'lateral.csv'), delimiter=',', skiprows=1)
	car = np.genfromtxt(os.path.join(pasta, 'car.csv'), delimiter=',', names=True)
	t, tq, em, pm, e, psi, st, sem, busca = lat.T
	v = np.interp(t, car['t'], car['v'])
	B = np.deg2rad(20)
	pred = np.clip(psi + np.arctan2(2.33 * e, 0.2 + np.maximum(v, 0)), -B, B)
	auto = np.abs(st - pred) < np.deg2rad(0.3)
	fig, ax = plt.subplots(4, 1, figsize=(15, 10.5), sharex=True)

	def sombra(a):
		a.fill_between(t, 0, 1, where=auto, transform=a.get_xaxis_transform(), color='#2a9d4b', alpha=.13, lw=0)

	ax[0].plot(t, 100 * e, color=AZUL); ax[0].axhline(0, color=CINZA, lw=.8); ax[0].set_ylabel('e [cm]\n(+ = centro à esquerda)')
	ax[1].plot(t, np.degrees(psi), color='#8a4fff'); ax[1].axhline(0, color=CINZA, lw=.8); ax[1].set_ylabel('ψe [graus]')
	ax[2].plot(t, np.degrees(st), color='#c77700', lw=2, label='st registrado (o que chegou às rodas)')
	ax[2].plot(t, np.degrees(pred), color='k', lw=1, ls='--', label='Stanley(e, ψe, v) recalculado')
	ax[2].set_ylabel('direção [graus]'); ax[2].legend(loc='upper right', fontsize=8)
	ax[3].plot(car['t'], car['v'], color='#444'); ax[3].plot(car['t'], car['vref'], color=CINZA, ls='--', label='vref'); ax[3].set_ylabel('v [m/s]'); ax[3].set_xlabel('t [s]')
	ax[3].legend(loc='upper right', fontsize=8)
	for a in ax:
		sombra(a); a.grid(alpha=.3)
	ax[0].set_title(f'{titulo}  —  verde = trechos em que st == Stanley (chave de DIREÇÃO em AUTO: {100 * auto.mean():.0f}% do tempo); fora do verde o rádio mandava na direção')
	plt.tight_layout()
	plt.savefig(os.path.join(SAIDA, '4_carro_real.png'), dpi=75)
	plt.close()
	return auto.mean()


def fig_quadros_reais(pasta):
	m = TC.carrega()
	arquivos = sorted(glob.glob(os.path.join(pasta, '*.png')))
	nomes, es, ps, ncones = [], [], [], []
	for f in arquivos:
		m._estado.clear()
		r = m.mede_cones(carrega_bgr(f), None)
		nomes.append(os.path.basename(f)[:-4].replace('quadro_', '')); ncones.append(len(m._estado['desenho_cones'][0]))
		es.append(np.nan if r is None else 100 * r[0]); ps.append(np.nan if r is None else np.degrees(r[1]))
	es, ps, i = np.array(es), np.array(ps), np.arange(len(arquivos))
	fig, ax = plt.subplots(3, 1, figsize=(15, 8.5), sharex=True)
	ax[0].bar(i, ncones, color=np.where(np.isnan(es), '#c9c9c9', '#7fb3e6')); ax[0].set_ylabel('cones detectados')
	ax[0].set_title(f'{len(arquivos)} quadros reais, em ordem (carro carregado à mão): barras cinza = SEM medida ({int(np.isnan(es).sum())}), azul = mediu ({int((~np.isnan(es)).sum())})')
	ax[1].plot(i, es, 'o-', color=AZUL, ms=4); ax[1].axhline(0, color=CINZA, lw=.8); ax[1].set_ylabel('e [cm]')
	ax[2].plot(i, ps, 'o-', color='#8a4fff', ms=4); ax[2].axhline(0, color=CINZA, lw=.8); ax[2].set_ylabel('ψe [graus]'); ax[2].set_xlabel('quadro')
	for a in ax:
		a.grid(alpha=.3)
	plt.tight_layout()
	plt.savefig(os.path.join(SAIDA, '5_quadros_reais.png'), dpi=75)
	plt.close()
	return int((~np.isnan(es)).sum()), len(arquivos)


if __name__ == '__main__':
	q = os.path.join(EXP, '20261029_205713', 'quadros')
	fig_pipeline([
		(os.path.join(q, 'quadro_000.009.png'), 'ensaio real 10/11, t = 0 s'),
		(os.path.join(q, 'quadro_012.812.png'), 'ensaio real 10/11, t = 12,8 s'),
		(os.path.join(q, 'quadro_005.046.png'), 'ensaio real 10/11, t = 5,0 s (carro girado)'),
	])
	print('1 ok'); fig_malha_fechada(); print('2 ok'); fig_erro_estatico(); print('3 ok')
	print('AUTO %:', fig_carro_real(os.path.join(EXP, '20261029_205713'), 'Ensaio real 10/11 (pasta 205713)')); print('4 ok')
	print('quadros reais com medida:', fig_quadros_reais(os.path.join(AQUI, '..', 'ensaios_cones', 'sel')))
