# -*- coding: utf-8 -*-
"""Replay de uma corrida de cones (camera.mp4 + car.csv + lateral.csv) pelo main.py, com o mapa ligado ou desligado.
O carro e de mentira: v e giroscopio (w_imu) vem do car.csv, o esterco do lateral.csv. MALHA ABERTA: so serve para comparar configuracoes e
achar por que uma medida falhou, nao para prever o que o carro faria.
Rodar de veiculo_real/analise:  python replay_mapa.py 20261030_002315 [t_ini t_fim]
Devolve, por quadro: t, medida (e, psi, c) ou None, cones no quadro, cones do mapa usados e o motivo da falha."""
import sys
import types

import numpy as np

import compara_controle as C

DT = 0.03
LAT = 0.08   # s -- do quadro captado ate o processamento terminar (visao no Pi)


def modulo(mapa, lh0, **chaves):
	m = C.carrega((C.REAL / 'main.py').read_text(encoding='utf-8'), f'main_replay_{mapa}')
	m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS, m.BUSCA_ARCO, m.BUSCA_RE, m.MAPA_CONES = 'cones', False, False, False, False, mapa
	m.LINHA_HORIZONTE = lh0
	m.H_CHAO = m.homografia_pinhole()
	for k, v in chaves.items():
		setattr(m, k, v)
	m.H_CHAO = m.homografia_pinhole()   # chaves como LINHA_HORIZONTE mudam a homografia e as linhas da visao
	m.CONE_LINHAS = (int(min(m.LINHA_HORIZONTE, 300)), m.CONE_LINHAS[1])
	m._estado.clear()
	m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
	return m


def motivo(m, t_quadro):
	# por que o corredor nao saiu: repete as checagens de _corredor_dos_cones com os cones que o mapa (ou o quadro) entregou
	cones = m._estado['desenho_cones'][0]
	if m.MAPA_CONES and 'mapa' in m._estado:
		pose = m._pose_em(t_quadro - m.MAPA_ATRASO_CAMERA)
		xm, ym = m._mapa_no_carro(m._estado['mapa'], pose)
		ok = (xm > 0.2) & (xm < m.X_MAX_CONES)
		x, y, verde = xm[ok], ym[ok], m._estado['mapa'][ok, 2] > 0.5
	else:
		x, y, verde = m._cones_no_chao(cones)
	if len(x) < m.CONE_MIN_PONTOS:
		return f'{len(x)} cones'
	aj = m.ajusta_corredor(x, y, verde, 0.0, None)
	if aj is None:
		return f'ajuste falhou ({len(x)} cones, trecho x {np.ptp(x):.1f} m)'
	arco, larg = m._arco_do_meio(aj)
	if larg is not None and not 0.4 < larg < 2.5:
		return f'largura {larg:.2f} m'
	e, psi, c = m._no_eixo(*arco)
	if abs(psi) > m.PSI_MAX_CONES:
		return f'psi {np.degrees(psi):+.0f} graus (> PSI_MAX_CONES)'
	if abs(e) > m.E_MAX_FITA:
		return f'|e| {e:+.2f} m (> E_MAX_FITA)'
	return 'ok?'


_VIDEOS = {}


def roda(run, mapa, t_ini=0.0, t_fim=1e9, guarda_mapa=False, escala_giro=1.0, giro='gyro', gancho=None, gancho_passo=None, **chaves):
	# escala_giro multiplica o giroscopio; giro = 'modelo' usa o w do modelo cinematico (car.csv w_model) em vez do giroscopio
	import av
	pasta = C.ROXO / run
	car = np.genfromtxt(pasta / 'car.csv', delimiter=',', names=True)
	lat = np.genfromtxt(pasta / 'lateral.csv', delimiter=',', names=True)
	ts = np.genfromtxt(pasta / 'video_timestamps.csv', delimiter=',', names=True)['t']
	m = modulo(mapa, float(lat['horizonte'][0]), **chaves)
	if run not in _VIDEOS:
		_VIDEOS[run] = [f.to_ndarray(format='bgr24') for f in av.open(str(pasta / 'camera.mp4')).decode(video=0)]
	frames = _VIDEOS[run]
	n = min(len(frames), len(ts))
	fake = types.SimpleNamespace(t=0.0, v=0.0, st=0.0, w_imu=0.0, w=0.0)
	saida, prox = [], 0
	for t in np.arange(0.0, min(ts[n - 1] + 0.5, lat['t'][-1], t_fim), DT):
		fake.t = t
		fake.v = float(np.interp(t, car['t'], car['v']))
		if giro == 'gyro':
			fake.w_imu = escala_giro * float(np.interp(t, car['t'], car['w_imu']))
		else:
			fake.w_imu, fake.w = np.nan, escala_giro * float(np.interp(t, car['t'], car['w_model']))
		fake.st = float(np.interp(t, lat['t'], lat['st']))
		m._atualiza_pose(fake)
		while prox < n and ts[prox] + LAT <= t:
			i, prox = prox, prox + 1
			if ts[i] < t_ini:
				continue
			medida = m.processa_quadro(frames[i], float(ts[i]))
			saida.append(dict(t=float(ts[i]), medida=medida, n_quadro=len(m._estado['desenho_cones'][0]), n_mapa=m._estado.get('n_mapa', np.nan),
			                  residuos=list(m._estado.get('mapa_res', [])), n_total=len(m._estado.get('mapa', ())), fonte=m._estado.get('fonte_mapa', 0),
			                  motivo=None if medida is not None else motivo(m, float(ts[i])),
			                  mapa=m._estado['mapa'].copy() if guarda_mapa and 'mapa' in m._estado else None,
			                  pose=m._pose_em(float(ts[i]) - m.MAPA_ATRASO_CAMERA) if guarda_mapa else None))
			if gancho is not None:   # gancho(m, imagem, t_quadro, medida): para desenhar/guardar o que o main.py viu neste quadro
				gancho(m, frames[i], float(ts[i]), medida)
		m.fita_prevista(fake)
		if gancho_passo is not None:   # gancho_passo(m, fake, t): a cada ciclo de controle, com o estado previsto (m._estado['fita']) que a direcao() usaria
			gancho_passo(m, fake, t)
	return saida, m


if __name__ == '__main__':
	run = sys.argv[1]
	t_ini, t_fim = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.0, 1e9)
	for mapa in (False, True):
		s, m = roda(run, mapa, t_ini, t_fim)
		com = [q for q in s if q['medida'] is not None]
		print(f"\nmapa {'LIGADO' if mapa else 'desligado'}: {len(com)}/{len(s)} quadros com medida ({100 * len(com) / max(len(s), 1):.0f}%)")
		falhas = {}
		for q in s:
			if q['medida'] is None:
				chave = q['motivo'].split('(')[0].split(' ')[0] if q['motivo'] else '?'
				falhas[chave] = falhas.get(chave, 0) + 1
		print('  motivos da falta de medida:', falhas)
		if mapa:
			for q in s[::5]:
				e = '' if q['medida'] is None else f"e {100 * q['medida'][0]:+5.0f} cm psi {np.degrees(q['medida'][1]):+4.0f}"
				print(f"  t {q['t']:5.1f} | quadro {q['n_quadro']:2d} cones | mapa {q['n_mapa']:3.0f} | {e}{q['motivo'] or ''}")
