# -*- coding: utf-8 -*-
"""Refaz no PC o que o Planejador (fva_car/caminho.py) calculou no carro. Rodar de veiculo_real/analise:
    python replay_caminho.py <pasta da corrida>     le caminho_quadros.npz (entradas e constantes) e compara os pontos quadro a quadro (< 1 mm)
    python replay_caminho.py --teste [pasta]        ensaio de bancada do CAMINHO = 'novo' no main.py com a corrida 20261030_044903 (malha aberta):
        fumaca com os logs gravados na pasta (default: uma pasta temporaria), sinais contra o metodo atual, falhas que tem de frear,
        replay dessa pasta e tempo por quadro
"""
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent


def modulo_caminho():
	s = importlib.util.spec_from_file_location('caminho_replay', AQUI.parent / 'fva_car' / 'caminho.py')   # sem importar o pacote (hardware)
	m = importlib.util.module_from_spec(s)
	s.loader.exec_module(m)
	return m


def replay(pasta, limite=1e-3):
	C = modulo_caminho()
	d = np.load(Path(pasta) / 'caminho_quadros.npz')
	p = {k[2:]: (d[k].item() if d[k].ndim == 0 else tuple(d[k].tolist())) for k in d.files if k.startswith('P_')}
	faltam = sorted(set(C.P) - set(p))
	assert not faltam, f"constantes do caminho.py que nao estao no arquivo (versao diferente da do carro?): {faltam}"
	planejador = C.Planejador(p)
	i_det = np.concatenate([[0], np.cumsum(d['n_det'])])
	i_pts = np.concatenate([[0], np.cumsum(d['n_pts'])])
	pior, diferentes, erros, ms = 0.0, [], 0, []
	for k, t in enumerate(d['t']):
		x, y, verde = (d[c][i_det[k]:i_det[k + 1]] for c in ('x', 'y', 'verde'))
		gravado = d['pts'][i_pts[k]:i_pts[k + 1]]
		if d['destrava'][k]:
			planejador.destrava()
		t0 = time.perf_counter()
		try:
			res = planejador.quadro(x, y, verde, tuple(float(a) for a in d['pose'][k]), float(t), int(d['salto'][k]))
			n, pts = res.n, res.pts
		except Exception as erro:
			print(f"   quadro t = {t:.3f}: erro no modulo: {erro!r}")
			n, pts = -1, np.zeros((0, 2))
		ms.append(1e3 * (time.perf_counter() - t0))
		erros += int(d['n'][k]) == -1
		if n != d['n'][k] or pts.shape != gravado.shape:
			diferentes.append(float(t))
			continue
		dif = float(np.hypot(*(pts - gravado).T).max()) if len(pts) else 0.0
		pior = max(pior, dif)
		if not dif < limite:
			diferentes.append(float(t))
	n_q = len(d['t'])
	print(f"replay de {pasta}:\n   {n_q} quadros, {int((d['n_pts'] > 1).sum())} com caminho, {int(d['destrava'].sum())} com destrava, saltos do odometro {sorted(set(d['salto'].tolist()))}, "
	      f"erros no carro {erros}\n   maior diferenca nos pontos {1e3 * pior:.6f} mm | quadros fora de {1e3 * limite:.0f} mm (ou com numero de pontos diferente): {len(diferentes)}"
	      f"{' em t = ' + str(diferentes[:10]) if diferentes else ''}\n   Planejador.quadro no PC: mediana {np.median(ms) if ms else 0:.1f} ms, p95 {np.percentile(ms, 95) if ms else 0:.1f} ms")
	return n_q > 0 and not diferentes


# ---------------------------------------------------------------- ensaio de bancada (--teste)
def arbitro(d, t, v, la, estado, reta, n_quadro, st_a, st_n):
	# (informativo) quando os metodos discordam, quem concorda com o gabarito? Stanley sobre o meio medido com as duas fileiras na corrida toda
	# (gabarito.py; sai do mesmo odometro e detector: nao e verdade de campo). So roda se o cache de deteccoes ja existe
	if not (AQUI / 'rotulos' / 'det_20261030_044903.npz').exists():
		return
	import gabarito as G
	g = G.constroi('20261030_044903')
	Q, tq = g['Q'], g['Q'][:, 0] - 0.2   # tq = instante da pose de cada linha
	x = np.flatnonzero(reta)
	linhas = []
	for k in x[np.sort(np.unique(n_quadro[x], return_index=True)[1])]:
		if not tq[0] <= t[k] <= tq[-1]:
			continue
		i = int(np.argmin(np.abs(tq - t[k])))
		agora = Q.copy()
		agora[i, 1:4] = [np.interp(t[k], tq, Q[:, j]) for j in (1, 2, 3)]
		y0, y6 = (G.y_do_gabarito(agora, i, g['grade'], g['centro'], L) for L in (0.0, 0.6))
		if np.isfinite(y0 + y6):
			st = np.clip(np.arctan2(y6 - y0, 0.6) + np.arctan2(2.33 * y0, 0.7 + v[k]), -0.349, 0.349)
			linhas.append((st, st_a[k], st_n[k]))
	ref, a, n = np.array(linhas).T
	m = np.abs(ref) > np.deg2rad(3.0)
	for nome, y in (('atual', a), ('novo', n)):
		print(f"   (informativo) esterco {nome:5s} contra o Stanley sobre o gabarito, retas: mesmo sinal em {int((np.sign(y) == np.sign(ref))[m].sum())}/{int(m.sum())} "
		      f"(|gabarito| > 3 graus), |erro| mediano {np.degrees(np.median(np.abs(y - ref))):.1f} graus")


def teste(pasta):
	import compara_controle as K
	src = (K.REAL / 'main.py').read_text(encoding='utf-8')
	base_src = (AQUI / 'rotulos' / 'main_base.py').read_text(encoding='utf-8')
	d = K.gravada()

	def novo(**chaves):
		m = K.carrega(src, 'main_novo')
		m.GUIA, m.CAMINHO = 'cones', 'novo'
		for k, v in chaves.items():
			setattr(m, k, v)
		return m

	def salva(m, car, destino):
		Path(destino).mkdir(parents=True, exist_ok=True)
		car.traj, car.save, car.logfile, car.u = [0], lambda: None, str(destino), 1.0
		m._salva_logs(car, *car.logs)
		assert car.u == -1.0, 'gravou os logs sem soltar o acelerador'

	freando = lambda s: (s[:, 2] <= -1.0) & (s[:, 3] == 0.0)   # saida = [t, st, u, vref]

	# 1. fumaca: a corrida inteira, com o video (texto e vista de cima) no caminho
	print("1. fumaca CAMINHO = 'novo', corrida inteira")
	m = novo()
	leis, video = [], [0]

	def olha(m, car):
		leis.append(m._estado['lei'])
		if len(leis) % 15 == 0:   # o que a thread de visao desenha: texto e vista de cima (fita com nan quando nao ha caminho)
			img = d.quadros[min(int(np.searchsorted(d.ts, car.t)), len(d.ts) - 1)]
			m._texto_video(car)
			m.painel_bev(img, car, img.shape[0])
			if importlib.util.find_spec('cv2'):
				m.quadro_visao(img, car)
			video[0] += 1

	saida, vistos, car = K.roda_cones(m, gancho=olha)
	salva(m, car, pasta)
	assert not m._estado.get('erro_visao') and not m._estado.get('erro_direcao'), 'erro engolido pelo main.py (ver as linhas acima)'
	arquivos = {n: Path(pasta) / n for n in ('lateral.csv', 'caminho.csv', 'caminho_quadros.npz', 'sonar.csv')}
	assert all(a.exists() for a in arquivos.values()), {n: a.exists() for n, a in arquivos.items()}
	cam = np.genfromtxt(arquivos['caminho.csv'], delimiter=',', names=True)
	lat = np.genfromtxt(arquivos['lateral.csv'], delimiter=',', names=True)
	assert len(cam) == len(lat) == len(saida)
	assert np.all(np.isfinite(saida)) and np.all(np.abs(saida[:, 1]) <= 0.35)
	estado = np.array([0 if l is None else l.estado for l in leis])
	v_max = np.array([0.0 if l is None else l.v_max for l in leis])
	anda = saida[:, 2] > -1.0
	assert np.all(saida[v_max <= 0, 2] == -1.0) and np.all(saida[v_max <= 0, 3] == 0.0), 'v_max 0 sem frear'
	assert anda.any(), 'o metodo novo nunca acelerou'
	print(f"   ok: {len(saida)} ciclos, {len(vistos)} quadros, sem excecao; lateral.csv {len(lat)} linhas, caminho.csv {len(cam)}, caminho_quadros.npz; video desenhado {video[0]} vezes\n"
	      f"   estado: sem caminho {int((estado == 0).sum())}, novo {int((estado == 1).sum())}, guardado {int((estado == 2).sum())} ciclos | acelerando {int(anda.sum())}, freando {int((~anda).sum())} | "
	      f"v_max quando > 0: mediana {np.median(v_max[v_max > 0]):.2f}, max {v_max.max():.2f} m/s | pasta: {pasta}")

	# 2. sinais contra o metodo atual, nas retas. No EIXO o e do metodo atual e extrapolado (a camera nao ve abaixo de ~0,8 m) e nas retas fica perto de
	# zero: o sinal ali nao diz nada. A convencao se confere onde os dois enxergam: o deslocamento lateral 1 m a frente (e + tan psi) e o esterco
	print("\n2. sinais contra o metodo atual nas retas (|w_imu| medio em +-0,5 s < 0,25 rad/s, v > 0,3, medida fresca, estado 1, fora de 31-37 s: carro virado na mao)")
	a = K.carrega(src, 'main_atual')
	a.GUIA = 'cones'
	assert a.CAMINHO == 'atual'
	saida_a, vistos_a, car_a = K.roda_cones(a)
	la = np.array(car_a.logs[1], float)
	t = saida[:, 0]
	giro = np.array([np.mean(np.abs(d.car['w_imu'][np.abs(d.car['t'] - ti) <= 0.5])) for ti in t])
	v = np.interp(t, d.car['t'], d.car['v'])
	e_a, st_a, e_n, st_n = la[:, 4], saida_a[:, 1], lat['e'], saida[:, 1]
	y_a, y_n = e_a + np.tan(la[:, 5]), e_n + np.tan(lat['psi_e'])
	reta = (giro < 0.25) & (v > 0.3) & (la[:, 0] - la[:, 1] < 0.6) & (estado == 1) & ~((t > 31.0) & (t < 37.0))

	def vinte(filtro):
		# 20 quadros (um ciclo por quadro do metodo novo) espalhados; o filtro so olha o TAMANHO dos dois, nunca o sinal
		x = np.flatnonzero(reta & filtro)
		x = x[np.sort(np.unique(cam['n'][x], return_index=True)[1])]
		assert len(x) >= 10, f'so {len(x)} quadros de reta'
		return x, x[np.unique(np.round(np.linspace(0, len(x) - 1, 20)).astype(int))]

	conta = {}
	for nome, ya, yn, minimo, escala, unidade in (('lado do caminho 1 m a frente', y_a, y_n, 0.08, 100.0, 'cm'), ('esterco', st_a, st_n, np.deg2rad(3.0), 180 / np.pi, 'graus')):
		todos, k = vinte((np.abs(ya) > minimo) & (np.abs(yn) > minimo))
		igual = np.sign(ya) == np.sign(yn)
		conta[nome] = (igual[k].mean(), igual[todos].mean())
		print(f"   {nome} (os dois acima de {escala * minimo:.0f} {unidade}):  " + '  '.join(f"t {t[j]:.1f}: {escala * ya[j]:+.0f}/{escala * yn[j]:+.0f}" for j in k))
		print(f"      atual/novo com o mesmo sinal: {int(igual[k].sum())}/{len(k)} nos escolhidos, {int(igual[todos].sum())}/{len(todos)} em todos")
	# convencao de sinais: o lado do caminho tem de bater; o esterco soma o e do eixo (ver abaixo), entao aqui so se exige que nao esteja espelhado
	assert conta['lado do caminho 1 m a frente'][0] >= 0.9, 'lado do caminho discorda do metodo atual na reta'
	assert conta['esterco'][1] > 0.6, 'esterco com sinal trocado em relacao ao metodo atual'
	arbitro(d, t, v, la, estado, reta, cam['n'], st_a, st_n)
	todos, k = vinte(np.abs(e_a) >= 0.0)
	print(f"   (informativo) e no eixo, sem filtro de tamanho: mesmo sinal em {int((np.sign(e_a) == np.sign(e_n))[todos].sum())}/{len(todos)}; "
	      f"mediana |e atual| {100 * np.median(np.abs(e_a[todos])):.1f} cm, |e novo| {100 * np.median(np.abs(e_n[todos])):.1f} cm, |diferenca| {100 * np.median(np.abs(e_n - e_a)[todos]):.1f} cm")

	# 3. falhas: todas tem de frear
	print("\n3. falhas")
	sao = lambda t0: np.all(anda[(t >= t0 - 1.0) & (t < t0 + 1.5)])
	T = next(float(x) for x in t if x > 5.0 and sao(x))   # trecho em que, sem falha, o carro esta acelerando
	print(f"   falha injetada em t = {T:.2f} s (sem falha o carro acelera de {T - 1:.1f} a {T + 1.5:.1f} s)")

	s, _, _ = K.roda_cones(novo(), t_fim=T + 3.0, congela=T)
	t_bom = float(d.ts[d.ts < T][-1])
	f = freando(s)
	t_freio = float(s[(s[:, 0] > t_bom) & f, 0][0])
	assert np.all(s[(s[:, 0] >= T - 1.0) & (s[:, 0] < T), 2] > -1.0)
	assert t_freio - t_bom <= 0.6 and np.all(f[s[:, 0] >= t_freio]), (t_freio - t_bom)
	print(f"   ok camera congelada: ultimo quadro bom {t_bom:.3f}, freia em {t_freio:.3f} ({t_freio - t_bom:.2f} s depois; limite 0,6) e fica freado")

	for nome, i_obj, metodo in (('Planejador (thread da visao)', 1, 'quadro'), ('Condutor (thread de controle)', 2, 'ciclo')):
		posto = []

		def quebra(m, car, i_obj=i_obj, metodo=metodo, posto=posto):
			if car.t >= T and not posto:
				def erro(*a, **k):
					raise RuntimeError('falha injetada')
				setattr(m._estado['novo'][i_obj], metodo, erro)
				posto.append(car.t)

		m = novo()
		s, q, _ = K.roda_cones(m, t_fim=T + 3.0, gancho=quebra)
		if metodo == 'quadro':
			t_q = next(x for x, _, _ in q if x + K.LAT > posto[0])   # 1o quadro que cai no erro
			limite = float(s[s[:, 0] >= t_q + K.LAT, 0][0])
			assert m._estado['caminho'] is None
		else:
			limite = float(s[s[:, 0] > posto[0], 0][0])
		f = freando(s)
		t_freio = float(s[(s[:, 0] > posto[0]) & f, 0][0])
		assert t_freio <= limite + 1e-9 and np.all(f[s[:, 0] >= t_freio]) and np.all(np.isfinite(s[:, 1]))
		print(f"   ok excecao no {nome}: injetada em {posto[0]:.3f}, freia em {t_freio:.3f} (1o ciclo possivel {limite:.3f}), fica freado, esterco finito")

	for t0, nome in ((0.0, 'desde a partida'), (T, f'a partir de {T:.2f} s')):
		s, _, _ = K.roda_cones(novo(), t_fim=20.0 if t0 == 0.0 else T + 3.0, sem_giro=t0)
		depois = s[:, 0] >= t0
		assert np.all(freando(s)[depois]), 'acelerou sem giroscopio'
		print(f"   ok sem giroscopio {nome}: {int(depois.sum())} ciclos, nenhum com acelerador")
	pisca = novo()

	def um_nan(m, car):
		if abs(car.t - T) < 0.02:
			m._estado['sem_giro'] = True

	s, _, _ = K.roda_cones(pisca, t_fim=T + 3.0, gancho=um_nan)
	assert np.all(freando(s)[s[:, 0] > T + 0.02])
	print("   ok a marca de sem giroscopio vale ate o fim da corrida")

	m = novo()
	reg = []
	mapa_novo = []

	def vigia(m, car):
		_, planejador, condutor = m._estado['novo']
		reg.append((car.t, m._estado.get('saltos', 0), m._estado['lei'], condutor.guardado is None, int((planejador.mapa[:, 5] >= 2).sum())))
		if car.t >= T - 0.5 and 'quadro' not in vars(planejador):
			original = planejador.quadro

			def quadro(*a, **k):
				res = original(*a, **k)
				if res.salto == 1 and not mapa_novo:
					mapa_novo.append((res.t, planejador.mapa.copy()))
				return res
			planejador.quadro = quadro

	s, _, car_b = K.roda_cones(m, t_fim=T + 4.0, buraco=(T, T + 0.6), gancho=vigia)
	antes = [r for r in reg if r[0] < T]
	depois = [r for r in reg if r[0] >= T + 0.6]
	t1, saltos, lei, sem_guardado, _ = depois[0]
	assert antes[-1][1] == 0 and antes[-1][4] >= 2 and not antes[-1][3]
	assert saltos == 1 and lei.v_max == 0 and lei.e is None and sem_guardado
	assert mapa_novo and np.all(mapa_novo[0][1][:, 5] == 1), 'cones de antes do buraco sobreviveram'
	volta = s[(s[:, 0] >= T + 0.6) & (s[:, 2] > -1.0), 0]
	assert not len(volta) or volta[0] > mapa_novo[0][0]
	print(f"   ok buraco de controle de 0,6 s: antes {antes[-1][4]} cones confirmados e caminho guardado; no 1o ciclo depois ({t1:.3f}) saltos = 1, freando, guardado descartado; "
	      f"1o mapa novo (quadro {mapa_novo[0][0]:.3f}) so com cones de 1 vista ({len(mapa_novo[0][1])}); volta a acelerar em {volta[0] if len(volta) else float('nan'):.3f}")
	pasta_buraco = Path(pasta) / 'buraco'
	salva(m, car_b, pasta_buraco)

	# CAMINHO 'novo' com GUIA 'fita' = metodo de hoje (e o caminho.py nem e carregado)
	imagens = K.quadros('20261029_194358')
	saidas = []
	for fonte, extra in ((base_src, {}), (src, {'CAMINHO': 'novo'})):
		m = K.carrega(fonte, 'main_fita')
		m.GUIA, m.ADAS_ON, m.GRAVA_QUADROS = 'fita', False, False
		for k, val in extra.items():
			setattr(m, k, val)
		saidas.append(K.corrida(m, imagens))
		giro_perdido = K.carro_falso()
		giro_perdido.w_imu = np.nan
		for t_ in (1.0, 1.03, 2.0, 2.03):   # buraco e giroscopio ausente no _atualiza_pose: nada do metodo novo pode ser marcado
			giro_perdido.t = t_
			m._atualiza_pose(giro_perdido)
		assert not m._novo() if extra else True
		assert not {'novo', 'saltos', 'sem_giro', 'cam_quadros', 'cam_ciclos'} & set(m._estado) and 'fva_car.caminho' not in sys.modules
	dif = np.abs(saidas[0] - saidas[1]).max()
	assert dif == 0.0, dif
	print(f"   ok CAMINHO 'novo' com GUIA 'fita': {len(saidas[0])} ciclos em {len(imagens)} quadros reais de fita, diferenca maxima para o main_base {dif:.3f}; caminho.py nao carregado")

	# 4. replay
	print("\n4. replay")
	assert replay(pasta), 'replay nao reproduz os pontos'
	assert replay(pasta_buraco), 'replay (com buraco no odometro) nao reproduz os pontos'

	# 5. tempo
	print("\n5. processa_quadro no PC, nos quadros gravados")
	for nome, q in (('atual', vistos_a), ('novo', vistos)):
		ms = np.array([x[2] for x in q])
		print(f"   {nome:5s}: {len(ms)} quadros, mediana {np.median(ms):.1f} ms, media {ms.mean():.1f}, p95 {np.percentile(ms, 95):.1f}, max {ms.max():.1f}")
	pi = d.lat['proc_ms'][np.isfinite(d.lat['proc_ms'])]
	print(f"   (no Pi, nesta corrida, o metodo atual registrou proc_ms mediana {np.median(pi):.0f} ms, p95 {np.percentile(pi, 95):.0f} ms)")
	print("\nTUDO PASSOU")


if __name__ == '__main__':
	if len(sys.argv) > 1 and sys.argv[1] == '--teste':
		teste(Path(sys.argv[2]) if len(sys.argv) > 2 else Path(tempfile.mkdtemp(prefix='fumaca_caminho_')))
	elif len(sys.argv) == 2:
		sys.exit(0 if replay(sys.argv[1]) else 1)
	else:
		sys.exit(__doc__)
