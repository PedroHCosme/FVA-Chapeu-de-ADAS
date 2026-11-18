# -*- coding: utf-8 -*-
"""Graficos da malha fechada (sim_curva_mapa.py). Rodar de veiculo_real/analise depois de sim_curva_mapa.py:  python plota_sim_curva.py
Le rotulos/sim_depois.pkl (codigo de hoje), sim_antes.pkl (antes das correcoes de 18/11), sim_robustez.pkl e sim_robustez2.pkl (antes/depois do portao de psi).
Grava figuras_chaves/9_sim_curva_R18.png, 11_sim_resumo.png, 12_sim_robustez.png, 13_deadlock_antes_depois.png"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).resolve().parent
L = 0.36
# Okabe-Ito (seguro para daltonismo): uma cor por configuracao, fixa em todos os graficos
COR = {'sem mapa + nitido': '#7f7f7f', 'sem mapa + fuzzy': '#0072B2', 'mapa + nitido': '#E69F00', 'mapa + fuzzy': '#009E73'}
STATUS = {'chegou': '#cfeadf', 'parado ha 5 s': '#fbe3b0', 'saiu do corredor': '#f4c3b0'}
carrega = lambda nome: pickle.load(open(AQUI / 'rotulos' / f'{nome}.pkl', 'rb'))


def acha(res, cenario, nome):
    return next(r for r in res if r['cenario'] == cenario and r['cfg']['nome'] == nome)


def ponto_de_parada(r):
    P = r['passo']
    i = np.flatnonzero((P[:, 4] < 0.03) & (P[:, 0] > 3.0))
    return None if not len(i) else i[0]


def frente(P):
    return P[:, 1] + L * np.cos(P[:, 3]), P[:, 2] + L * np.sin(P[:, 3])


def cones_no_mapa(ax, r):
    for cor, marca, c in (('verde', '^', '#2e7d32'), ('vermelho', 'v', '#c62828')):
        pts = np.array([(x, y) for k, x, y in r['mundo_cones'] if k == cor])
        ax.plot(pts[:, 0], pts[:, 1], marca, color=c, ms=4.5, alpha=0.7, ls='none', label=f'cone {cor}')
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')


def fig_curva(depois, cenario, arquivo):
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    ax_t, ax_e, ax_v, ax_f = ax.ravel()
    ref = acha(depois, cenario, 'mapa + fuzzy')
    cones_no_mapa(ax_t, ref)
    for nome in COR:
        r = acha(depois, cenario, nome)
        P = r['passo']
        xf, yf = frente(P)
        tr = '-' if r['cfg']['fuzzy'] else (0, (4, 3))   # com o mapa o fator e sempre 1: nitido e fuzzy coincidem, o nitido vai tracejado por baixo
        lw = 2.2 if r['cfg']['fuzzy'] else 3.2
        ax_t.plot(xf, yf, ls=tr, color=COR[nome], lw=lw, label=nome)
        i = ponto_de_parada(r)
        if i is not None:
            ax_t.plot(xf[i], yf[i], 'X', color=COR[nome], ms=13, mec='k', zorder=5)
        ax_e.plot(P[:, 0], 100 * P[:, 11], ls=tr, color=COR[nome], lw=lw)
        ax_v.plot(P[:, 0], P[:, 4], ls=tr, color=COR[nome], lw=lw)
        if r['cfg']['fuzzy']:
            ax_f.plot(P[:, 0], P[:, 7], color=COR[nome], lw=1.8)
    ax_t.set_title('vista de cima: eixo dianteiro (X = onde o carro parou e nao saiu mais)')
    ax_t.set_ylim(-7.5, 1.5)
    ax_t.legend(fontsize=8, ncol=2, loc='lower left')
    ax_e.axhline(0, color='k', lw=0.6)
    ax_e.axhspan(-60, 60, color='0.93', zorder=0)
    ax_e.set_ylim(-100, 100)
    ax_e.set_title('erro lateral verdadeiro ao centro (cm); faixa cinza = dentro dos cones')
    ax_e.set_xlabel('t (s)')
    ax_v.set_title('velocidade (m/s)')
    ax_v.set_xlabel('t (s)')
    ax_f.set_title('fator do supervisor fuzzy (so as configuracoes com fuzzy; < 0,1 o carro freia)')
    ax_f.set_xlabel('t (s)')
    ax_f.set_ylim(-0.05, 1.05)
    fig.suptitle(f'Simulacao em malha fechada, main.py inteiro: {cenario}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=110)
    plt.close(fig)


def celula(r):
    P = r['passo']
    if r['motivo'] == 'chegou':
        return 'chegou\n' + f"{r['t_fim']:.0f} s, v {P[P[:, 0] > 3, 4].mean():.2f}"
    return {'parado ha 5 s': 'PAROU', 'saiu do corredor': 'SAIU'}[r['motivo']] + f"\nmedida {100 * r['com_medida']:.0f}%"


def fig_resumo(depois, antes, arquivo):
    cenarios = list(dict.fromkeys(r['cenario'] for r in depois))
    nomes = list(COR)
    fig, (ax_g, ax_b) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[3, 2]))
    for i, c in enumerate(cenarios):
        for j, n in enumerate(nomes):
            r = acha(depois, c, n)
            ax_g.add_patch(plt.Rectangle((j, len(cenarios) - 1 - i), 1, 1, fc=STATUS[r['motivo']], ec='white', lw=2))
            ax_g.text(j + 0.5, len(cenarios) - 1 - i + 0.5, celula(r), ha='center', va='center', fontsize=8.5)
    ax_g.set_xlim(0, len(nomes))
    ax_g.set_ylim(0, len(cenarios))
    ax_g.set_xticks(np.arange(len(nomes)) + 0.5)
    ax_g.set_xticklabels(nomes, fontsize=9)
    ax_g.xaxis.tick_top()
    ax_g.set_yticks(np.arange(len(cenarios)) + 0.5)
    ax_g.set_yticklabels(cenarios[::-1], fontsize=8.5)
    ax_g.tick_params(length=0)
    for s in ax_g.spines.values():
        s.set_visible(False)
    ax_g.set_title('resultado por cenario e configuracao (verde = chegou, laranja = PAROU, vermelho = SAIU do corredor)\n"v" = velocidade media; "medida" = quadros com corredor lido',
                   fontsize=9.5, pad=34)
    comuns = [c for c in cenarios if any(r['cenario'] == c for r in antes)]
    y = np.arange(len(comuns))[::-1]
    va = [acha(antes, c, 'mapa + fuzzy')['passo'] for c in comuns]
    vd = [acha(depois, c, 'mapa + fuzzy')['passo'] for c in comuns]
    mv = lambda P: P[P[:, 0] > 3, 4].mean()
    ax_b.barh(y + 0.19, [mv(P) for P in va], 0.36, color='#bbbbbb', label='antes (carimbo da medida 0,2 s no passado)')
    ax_b.barh(y - 0.19, [mv(P) for P in vd], 0.36, color=COR['mapa + fuzzy'], label='depois (corrigido)')
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([c.split(' (')[0].split(',')[0] + (',' + c.split(',', 1)[1] if ',' in c else '') for c in comuns], fontsize=8)
    ax_b.set_xlabel('velocidade media (m/s), mapa + fuzzy')
    ax_b.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    ax_b.set_title('mapa + fuzzy: o carro andava 35% mais devagar sem motivo', fontsize=10)
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=110)
    plt.close(fig)


def fig_robustez(antes, depois, arquivo, rotulos=('antes: PSI_MAX_CONES 40 graus sempre', 'depois: ate 70 graus se concorda com a previsao')):
    cenarios = list(dict.fromkeys(r['cenario'] for r in depois))
    fig, ax = plt.subplots(figsize=(12, 5.4))
    for i, c in enumerate(cenarios):
        for j, (res, rot) in enumerate(((antes, 'antes do portao de psi'), (depois, 'depois'))):
            r = next(x for x in res if x['cenario'] == c)
            ax.add_patch(plt.Rectangle((j, len(cenarios) - 1 - i), 1, 1, fc=STATUS[r['motivo']], ec='white', lw=2))
            ax.text(j + 0.5, len(cenarios) - 1 - i + 0.5, celula(r) + (f"\n|e| max {100 * r['e_max']:.0f} cm" if r['motivo'] == 'chegou' else ''), ha='center', va='center', fontsize=8.5)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, len(cenarios))
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(list(rotulos), fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(cenarios)) + 0.5)
    ax.set_yticklabels(cenarios[::-1], fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Estresse do mapa na curva mais fechada (R 1,5 m), mapa + fuzzy', fontsize=11, pad=34)
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=110)
    plt.close(fig)


def fig_deadlock(antes, depois, cenario, arquivo):
    fig, (ax_t, ax_v, ax_e) = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    ra = next(r for r in antes if r['cenario'] == cenario)
    rd = next(r for r in depois if r['cenario'] == cenario)
    cones_no_mapa(ax_t, rd)
    for r, cor, rot in ((ra, '#D55E00', 'antes: para e nao sai mais'), (rd, '#009E73', 'depois: completa')):
        P = r['passo']
        xf, yf = frente(P)
        ax_t.plot(xf, yf, '-', color=cor, lw=2.4, label=rot)
        i = ponto_de_parada(r)
        if i is not None:
            ax_t.plot(xf[i], yf[i], 'X', color=cor, ms=14, mec='k', zorder=5)
        ax_v.plot(P[:, 0], P[:, 4], color=cor, lw=2)
        ax_e.plot(P[:, 0], 100 * P[:, 11], color=cor, lw=2)
    ax_t.legend(fontsize=8, loc='lower left')
    ax_t.set_title('vista de cima (X = parou)')
    ax_v.set_title('velocidade (m/s)')
    ax_v.set_xlabel('t (s)')
    ax_e.axhspan(-60, 60, color='0.93', zorder=0)
    ax_e.set_title('erro lateral verdadeiro (cm)')
    ax_e.set_xlabel('t (s)')
    fig.suptitle(f'Travamento reproduzido com o mapa ligado: {cenario}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    depois, antes = carrega('sim_depois'), carrega('sim_antes')
    fig_curva(depois, 'curva dir R 1.8 (fechada)', '9_sim_curva_R18.png')
    fig_resumo(depois, antes, '11_sim_resumo.png')
    r1, r2 = carrega('sim_robustez'), carrega('sim_robustez2')
    fig_robustez(r1, r2, '12_sim_robustez.png')
    fig_deadlock(r1, r2, 'R 1.5, direcao com atraso 0.3 s e ganho 0.7', '13_deadlock_antes_depois.png')
    print('graficos gravados em figuras_chaves/')
