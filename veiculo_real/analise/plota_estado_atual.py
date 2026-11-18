# -*- coding: utf-8 -*-
"""Graficos do estado ATUAL do main.py (depois da correcao do centro concentrico, 18/11), contra o estado anterior (rotulos/sim_depois.pkl, robustez2).
Antes:  python sim_curva_mapa.py --saida=sim_atual ; python sim_curva_mapa.py --robustez --saida=sim_robustez_atual
Rodar de veiculo_real/analise:  python plota_estado_atual.py   -> figuras_chaves/17_leitura_estatica.png, 18_sim_atual_resumo.png, 19_sim_atual_curva_R18.png, 20_sim_atual_robustez.png"""
import numpy as np
import matplotlib.pyplot as plt

import leitura_local as LL
import plota_sim_curva as P
import sim_curva_mapa as S

AQUI = P.AQUI


def centro_antigo(m):
    def arco(ajuste):
        s_verde, s_vermelho, p, k = ajuste
        if s_verde is not None and s_vermelho is not None:
            m._estado['verde_esquerda'] = bool(s_verde > s_vermelho)
            return ((s_verde + s_vermelho) / 2.0, p, k), abs(s_verde - s_vermelho) / np.sqrt(1.0 + p * p)
        meia = m._estado.get('largura', m.LARGURA_CORREDOR) / 2.0 * np.sqrt(1.0 + p * p)
        ve = m._estado.get('verde_esquerda', True)
        if s_verde is not None:
            return (s_verde - meia if ve else s_verde + meia, p, k), None
        return (s_vermelho + meia if ve else s_vermelho - meia, p, k), None
    m._arco_do_meio = arco


def perfil(am, patch=None, mundo='R2.5 dir'):
    sel = [a for a in am if a['mundo'] == mundo and abs(a['ev']) < 0.01 and abs(a['pv']) < 0.01]
    m = S.carrega_main({'mapa': False, 'fuzzy': False})
    if patch:
        patch(m)
    s, e, p = [], [], []
    for a in sel:
        m._estado.clear()
        m._estado['linha'] = (0, 0, 0, 0)
        z = m._corredor_dos_cones(a['x'], a['y'], a['verde'], None, [])
        s.append(a['s'])
        e.append(np.nan if z is None else 100 * (z[0] - a['ev']))
        p.append(np.nan if z is None else np.degrees((z[1] - a['pv'] + np.pi) % (2 * np.pi) - np.pi))
    return np.array(s), np.array(e), np.array(p)


def fig_leitura(arquivo):
    cam, mp = LL.carrega(), LL.mapa_ideal()
    cur = [('camera, centro antigo', cam, centro_antigo, '#7f7f7f', '--'), ('camera, centro novo (hoje)', cam, None, '#0072B2', '-'),
           ('mapa ideal, centro antigo', mp, centro_antigo, '#E69F00', '--'), ('mapa ideal, centro novo (hoje)', mp, None, '#009E73', '-')]
    fig, (ax_e, ax_p) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    R = 2.5
    for ax in (ax_e, ax_p):
        ax.axvspan(4.0, 4.0 + np.pi / 2 * R, color='0.93', zorder=0)
        ax.axhline(0, color='k', lw=0.6)
    for nome, am, patch, cor, ls in cur:
        s, e, p = perfil(am, patch)
        ax_e.plot(s, e, color=cor, ls=ls, lw=2, marker='o', ms=3, label=nome)
        ax_p.plot(s, p, color=cor, ls=ls, lw=2, marker='o', ms=3)
    ax_e.set_ylim(-60, 40)
    ax_e.set_ylabel('erro de e (cm): lido - verdade')
    ax_p.set_ylim(-40, 40)
    ax_p.set_ylabel('erro de psi (graus)')
    ax_p.set_xlabel('posicao do carro ao longo do corredor, s (m); faixa cinza = arco R 2,5 m')
    ax_e.legend(fontsize=9, ncol=2)
    ax_e.set_title('Leitura crua do corredor contra a verdade (carro no centro, sem ruido de pose, sem EKF): reta, arco R 2,5 m, reta\n'
                   'camera = so o que a imagem enxerga (x > 1,2 m); mapa ideal = cones de x > -0,6 m', fontsize=10)
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=110)
    plt.close(fig)


def fig_resumo(atual, antes, arquivo):
    cenarios = list(dict.fromkeys(r['cenario'] for r in atual))
    nomes = list(P.COR)
    fig, (ax_g, ax_b) = plt.subplots(1, 2, figsize=(17, 6.4), gridspec_kw=dict(width_ratios=[3, 2]))
    for i, c in enumerate(cenarios):
        for j, n in enumerate(nomes):
            r = P.acha(atual, c, n)
            ax_g.add_patch(plt.Rectangle((j, len(cenarios) - 1 - i), 1, 1, fc=P.STATUS[r['motivo']], ec='white', lw=2))
            ax_g.text(j + 0.5, len(cenarios) - 1 - i + 0.5, P.celula(r) + f"\n|e| RMS {100 * rms(r):.0f} cm", ha='center', va='center', fontsize=8.5)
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
    ax_g.set_title('main.py de hoje: resultado por cenario (verde = chegou, laranja = PAROU, vermelho = SAIU)\n"v" = velocidade media; |e| RMS = erro lateral verdadeiro', fontsize=9.5, pad=34)
    y = np.arange(len(cenarios))[::-1]
    for dy, res, cor, rot in ((0.19, antes, '#bbbbbb', 'antes da correcao do centro (sim_depois.pkl)'), (-0.19, atual, P.COR['mapa + fuzzy'], 'hoje')):
        ax_b.barh(y + dy, [100 * rms(P.acha(res, c, 'mapa + fuzzy')) for c in cenarios], 0.36, color=cor, label=rot)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([c.split(' (')[0] for c in cenarios], fontsize=8)
    ax_b.set_xlabel('erro lateral verdadeiro RMS (cm), mapa + fuzzy, t > 2 s')
    ax_b.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    ax_b.set_title('mapa + fuzzy: erro antes x hoje', fontsize=10)
    fig.tight_layout()
    fig.savefig(AQUI / 'figuras_chaves' / arquivo, dpi=110)
    plt.close(fig)


def rms(r):
    Pp = r['passo']
    k = (Pp[:, 0] > 2.0) & np.isfinite(Pp[:, 11])
    return float(np.sqrt(np.mean(Pp[k, 11] ** 2)))


if __name__ == '__main__':
    atual, antes = P.carrega('sim_atual'), P.carrega('sim_depois')
    fig_leitura('17_leitura_estatica.png')
    fig_resumo(atual, antes, '18_sim_atual_resumo.png')
    P.fig_curva(atual, 'curva dir R 1.8 (fechada)', '19_sim_atual_curva_R18.png')
    P.fig_robustez(P.carrega('sim_robustez2'), P.carrega('sim_robustez_atual'), '20_sim_atual_robustez.png', ('antes da correcao do centro', 'hoje'))
    print('graficos gravados em figuras_chaves/ (17 a 20)')
