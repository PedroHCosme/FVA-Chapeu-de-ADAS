# -*- coding: utf-8 -*-
"""Figuras do GUIA = 'cones' do main.py: (6) quadros REAIS com os cones detectados e o centro do corredor, bons e ruins;
(7) malha fechada em SIMULACAO (cones sinteticos, a mesma lei do main.py) e erro dos quadros reais contra os rotulos.
Rodar de veiculo_real/analise:  python plota_cones.py [6 7]   -> figuras_chaves/6_cones_reais.png, 7_cones_malha.png"""
import json
import os
import pickle
import sys
import types

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import compara_controle as C
import replay_video as RV
import testa_cones as TC
import testa_stanley as T

OUT = 'figuras_chaves'
os.makedirs(OUT, exist_ok=True)
AZUL, LARANJA, AQUA, CINZA, TINTA, VERDE_C, VERM_C = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984', '#0b0b0b', '#2f9e44', '#d1342f'
plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': CINZA, 'text.color': TINTA, 'axes.labelcolor': '#52514e'})
A = 'rotulos/'
quais = sys.argv[1:] or ['6', '7']


def fig_reais():
    M = {m['id']: m for m in json.load(open(A + 'manifesto.json', encoding='utf-8'))}
    R = {k: v for k, v in json.load(open(A + 'rotulos.json', encoding='utf-8')).items() if v['feito'] and not v['descartado']}
    hc = json.load(open(A + 'horizonte_por_corrida.json'))
    linhas = []
    for k, v in R.items():
        run = M[k]['run']
        lh = hc.get(run[9:], 100.0)
        m = RV.modulo('cones', dict(LINHA_HORIZONTE=lh))
        m.H_CHAO = m.homografia_pinhole()
        gt = RV.corredor_dos_rotulos(m, v, M[k])
        if gt is None or abs(gt[0]) > 0.8:   # corredor dos rotulos absurdo (e de metros): o quadro nao mostra um corredor ao redor do carro
            continue
        img = C.carrega_bgr(str(C.ROXO / run / 'quadros' / k.split('/')[1]))
        me = m.mede_cones(img, None)
        cones = m._estado['desenho_cones'][0]
        err = abs(me[0] - gt[0]) * 100 if me else np.nan
        linhas.append((k, run, lh, gt, me, err, img, cones, m))
    erros = np.array([l[5] for l in linhas])
    print(f'{len(linhas)} quadros com corredor rotulado | sem medida {100*np.mean(np.isnan(erros)):.0f}% | mediana {np.nanmedian(erros):.1f} cm | <10 cm {100*np.nanmean(erros<10):.0f}% | >30 cm {100*np.nanmean(erros>30):.0f}%')
    ordem = np.argsort(np.nan_to_num(erros, nan=1e3))
    bons = [linhas[i] for i in ordem if erros[i] < 6][::max(len(ordem) // 12, 1)][:3]
    meio = [linhas[i] for i in ordem if 10 < erros[i] < 30][:1]
    ruins = [linhas[i] for i in ordem[::-1] if np.isnan(erros[i]) or erros[i] > 30][:2]
    # rotulos de cada bloco
    quadros = [(l, 'bom') for l in bons] + [(l, 'medio') for l in meio] + [(l, 'ruim') for l in ruins]
    n = len(quadros)
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.6))
    for a, (l, tipo) in zip(ax.ravel(), quadros):
        k, run, lh, gt, me, err, img, cones, m = l
        a.imshow(img[..., ::-1])
        for c in cones:
            a.add_patch(Rectangle((c['u0'], c['v0']), c['largura'], c['altura'], fill=False, lw=1.8, edgecolor=VERDE_C if c['cor'] == 'verde' else VERM_C))
        if me:
            u, v = RV.curva_em_pixels(m, *me)
            a.plot(u, v, color=LARANJA, lw=3.2)
            msg = f'e medido {me[0]*100:+.0f} cm | rotulado {gt[0]*100:+.0f} cm | erro {err:.0f} cm'
        else:
            msg = f'SEM medida | rotulado e {gt[0]*100:+.0f} cm'
        cor = {'bom': '#0f7a4d', 'medio': '#9a6a00', 'ruim': '#b3261e'}[tipo]
        a.text(8, 28, msg, color='white', fontsize=10.5, bbox=dict(facecolor=cor, edgecolor='none', pad=3))
        a.text(8, 470, f'corrida {run[9:]}  |  {len(cones)} cones detectados  |  horizonte {lh:.0f}', color='white', fontsize=9, bbox=dict(facecolor='#0b0b0b99', edgecolor='none', pad=2))
        a.set_xticks([]); a.set_yticks([]); a.set_xlim(0, 640); a.set_ylim(480, 0)
    for a in ax.ravel()[n:]:
        a.axis('off')
    fig.suptitle(f'Cones em quadros REAIS (caixas = cones detectados; laranja = centro do corredor medido). {len(linhas)} quadros com corredor rotulado: '
                 f'sem medida {100*np.mean(np.isnan(erros)):.0f}%, discorda do rotulo em mais de 30 cm em {100*np.nanmean(erros>30):.0f}% dos medidos', y=0.995, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/6_cones_reais.png', dpi=105)
    return erros


def malha_traj(cones, T_TOTAL=14.0, DT=0.02, TAU_SERVO=0.10, v=1.0, x=0.0, y=-0.2, th=np.deg2rad(10), FPS=15):
    m = TC.carrega()
    m._estado['linha'] = (0.0, 0.0, 0.0, 0.0)
    car = types.SimpleNamespace(t=0.0, v=v, st=0.0)
    st, quadro, caminho, passo_quadro = 0.0, None, [], max(int(round(1.0 / (FPS * DT))), 1)
    for k in range(int(T_TOTAL / DT)):
        car.t = k * DT
        xf, yf = x + T.L * np.cos(th), y + T.L * np.sin(th)
        if k % passo_quadro == 0:
            if quadro is not None:
                m.processa_quadro(*quadro)
            quadro = (TC.renderiza(cones, xf, yf, th), car.t)
        car.st = float(np.clip(m.direcao(car), -0.349, 0.349))
        st += DT / TAU_SERVO * (car.st - st)
        x, y, th = x + v * np.cos(th) * DT, y + v * np.sin(th) * DT, th + v / T.L * np.tan(st) * DT
        caminho.append((car.t, x + T.L * np.cos(th), y + T.L * np.sin(th), th, car.st))
    return np.array(caminho)


def fig_malha(erros_reais):
    reta = TC.corredor_reto(14.0)
    R, x_reta = 4.0, 3.0
    curva = TC.corredor_em_curva(R, x_reta)
    cam_reta = malha_traj(reta)
    cam_curva = malha_traj(curva, T_TOTAL=12.0)

    def erro_curva(xf, yf):
        return yf if xf < x_reta else R - np.hypot(xf - x_reta, yf - R)
    e_reta = cam_reta[:, 2]
    e_curva = np.array([erro_curva(x, y) for x, y in cam_curva[:, 1:3]])
    fig = plt.figure(figsize=(17, 9))
    g = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    for j, (nome, cones, cam, xlim, ylim) in enumerate((('Reta: sai 20 cm fora e 10 graus torto', reta, cam_reta, (-1, 14), (-1.4, 1.4)),
                                                         ('Curva de raio 4 m (centro): mesma partida', curva, cam_curva, (-1, 10), (-1.2, 8.8)))):
        a = fig.add_subplot(g[0, j])
        for cor, x, y in cones:
            a.scatter([x], [y], s=26, marker='^', color=VERDE_C if cor == 'verde' else VERM_C, zorder=2)
        a.plot(cam[:, 1], cam[:, 2], color=LARANJA, lw=2.6, zorder=3, label='eixo dianteiro (caminho do carro)')
        a.scatter([cam[0, 1]], [cam[0, 2]], s=60, color=TINTA, zorder=4); a.text(cam[0, 1], cam[0, 2] - 0.28, 'partida', ha='center', fontsize=9)
        a.set_aspect('equal'); a.set_xlim(*xlim); a.set_ylim(*ylim); a.set_xlabel('x [m]'); a.set_ylabel('y [m]')
        a.set_title(nome, loc='left', fontsize=11)
        a.text(0.99, 0.97, 'laranja = caminho do eixo dianteiro', transform=a.transAxes, ha='right', va='top', fontsize=8.5, color='#52514e')
    b = fig.add_subplot(g[0, 2])
    b.plot(cam_reta[:, 0], 100 * e_reta, color=AZUL, lw=2.2, label='reta')
    b.plot(cam_curva[:, 0], 100 * e_curva, color=AQUA, lw=2.2, label='curva R 4 m (+ = para dentro)')
    b.axhline(0, color=CINZA, lw=0.8)
    b.set_xlabel('tempo [s]'); b.set_ylabel('erro lateral ao centro do corredor [cm]'); b.legend(frameon=False, fontsize=9)
    b.set_title('Erro lateral no tempo (simulacao)', loc='left', fontsize=11)
    c = fig.add_subplot(g[1, 0])
    c.plot(cam_reta[:, 0], np.degrees(cam_reta[:, 4]), color=AZUL, lw=1.8, label='reta'); c.plot(cam_curva[:, 0], np.degrees(cam_curva[:, 4]), color=AQUA, lw=1.8, label='curva')
    c.axhline(20, color=CINZA, ls='--', lw=0.8); c.axhline(-20, color=CINZA, ls='--', lw=0.8)
    c.set_xlabel('tempo [s]'); c.set_ylabel('esterco comandado [graus]'); c.set_title('Esterco (limite +-20 graus)', loc='left', fontsize=11); c.legend(frameon=False, fontsize=9)
    d = fig.add_subplot(g[1, 1])
    ok = erros_reais[~np.isnan(erros_reais)]
    xs = np.sort(ok)
    d.plot(xs, 100 * np.arange(1, len(xs) + 1) / len(erros_reais), color=LARANJA, lw=2.4, drawstyle='steps-post')
    d.axhline(100 * len(ok) / len(erros_reais), color=CINZA, ls=':', lw=1)
    d.text(xs.max() * 0.98, 100 * len(ok) / len(erros_reais) + 2, f'{100*len(ok)/len(erros_reais):.0f}% dos quadros tem medida', ha='right', fontsize=9)
    d.set_xlabel('|e medido - e do corredor dos seus rotulos| [cm]'); d.set_ylabel('% dos quadros rotulados (acumulado)'); d.set_ylim(0, 105)
    d.set_title(f'REAL: concordancia com os rotulos ({len(erros_reais)} quadros, so o detector)', loc='left', fontsize=11)
    f = fig.add_subplot(g[1, 2]); f.axis('off')
    f.text(0, 0.95, 'O que cada painel prova e o que nao prova', fontsize=11, fontweight='bold', va='top')
    f.text(0, 0.82, ('- Simulacao (paineis de cima e esterco): a lei do main.py\n  converge ao centro e segue a curva com cones perfeitos,\n  1 quadro de atraso e servo de 1a ordem. O esterco da\n  curva tem picos de 10-15 graus a cada ~1 s (cones\n  entrando e saindo do campo): jitter a tratar.\n'
                     '- Real (quadros e curva): so a PERCEPCAO, quadro a quadro.\n  O "erro" e contra o corredor dos SEUS rotulos, montado\n  com as mesmas deteccoes corrigidas: 0 cm = o rotulador\n  nao precisou corrigir; NAO e erro contra o chao real.\n'
                     '- NAO existe corrida real de cones em malha fechada\n  (as primeiras falharam por esterco no modo RC do radio).'), fontsize=9.5, va='top', linespacing=1.35)
    fig.tight_layout()
    fig.savefig(f'{OUT}/7_cones_malha.png', dpi=105)
    print('malha: reta |e| max depois de 6 s', f'{100*np.abs(e_reta[cam_reta[:,0]>6]).max():.1f} cm', '| curva', f'{100*np.abs(e_curva[cam_curva[:,0]>6]).max():.1f} cm')


if __name__ == '__main__':
    erros = fig_reais() if '6' in quais or '7' in quais else None
    if '7' in quais:
        fig_malha(erros)
    print('feito')
