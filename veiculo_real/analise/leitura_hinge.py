# -*- coding: utf-8 -*-
"""Experimento: ajuste do corredor com UMA troca de curvatura (reta->arco ou arco->reta), sobre o cache de leitura_local.py.
Modelo (centro de cada fileira):  y = s_cor + p*x + k*r2 + dk*max(0, x - x0)^2, r2 = x^2+y^2.
k = curvatura (metade) junto ao carro; dk = mudanca de curvatura a partir de x0 (x0 em grade). Escolhe-se o modelo de menor RSS ponderado com penalidade por parametro.
(e, psi, c) = o circulo (s, p, k) em x = 0: igual ao main.py. Rodar de veiculo_real/analise:  python leitura_hinge.py"""
import numpy as np

import leitura_local as LL

X0S = (0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0)


def monta_patch(ganho=0.6, x0s=X0S, usa_hinge=True):
    """ganho: o modelo com troca precisa reduzir o RSS ponderado a menos de `ganho` do modelo sem troca."""
    def patch(m):
        orig_aj, orig_fora = m._ajusta_fileiras, m._fora_das_fileiras
        estado = {}

        def aj(x, y, verde, k_fixo, previsto=None):
            base = orig_aj(x, y, verde, k_fixo, previsto)
            estado['hinge'] = None
            if base is None or not usa_hinge or len(x) < m.CONE_MIN_CURVA + 2 or np.ptp(x) < 2.0:
                return base
            ha_esq, ha_dir = verde.any(), (~verde).any()
            r2 = x * x + y * y
            peso = 1.0 / np.maximum(x, 0.5) ** 2
            cols = ([verde.astype(float)] if ha_esq else []) + ([(~verde).astype(float)] if ha_dir else []) + [x, r2]

            def resolve(extra):
                A = np.column_stack(cols + ([extra] if extra is not None else [])) * peso[:, None]
                sol, *_ = np.linalg.lstsq(A, y * peso, rcond=None)
                return sol, float(np.sum((A @ sol - y * peso) ** 2))

            sol0, rss0 = resolve(None)
            melhor = (rss0, None, sol0)
            for x0 in x0s:
                if np.count_nonzero(x > x0) < 2 or np.count_nonzero(x < x0) < 3:
                    continue
                sol, rss = resolve(np.maximum(0.0, x - x0) ** 2)
                if rss < melhor[0]:
                    melhor = (rss, x0, sol)
            rss, x0, sol = melhor
            if x0 is None or rss > ganho * rss0:
                return base
            n = int(ha_esq) + int(ha_dir)
            sv = sol[0] if ha_esq else None
            sr = sol[int(ha_esq)] if ha_dir else None
            estado['hinge'] = (x0, sol[-1])
            return sv, sr, sol[n], sol[n + 1]

        def fora(x, y, verde, ajuste):
            s_verde, s_vermelho, p, k = ajuste
            h = estado.get('hinge')
            if h is None:
                return orig_fora(x, y, verde, ajuste)
            x0, dk = h
            s = np.where(verde, s_verde if s_verde is not None else 0.0, s_vermelho if s_vermelho is not None else 0.0)
            qh = np.maximum(0.0, x - x0)
            F = s + p * x + k * (x * x + y * y) + dk * qh ** 2 - y
            grad = np.hypot(p + 2 * k * x + 2 * dk * qh, 2 * k * y - 1.0)
            return np.abs(F) / grad
        m._ajusta_fileiras, m._fora_das_fileiras = aj, fora
    return patch


if __name__ == '__main__':
    am = LL.carrega()
    LL.avalia('disco', am)
    LL.avalia('sem hinge (mesmo codigo)', am, monta_patch(usa_hinge=False))
    for g in (0.3, 0.5, 0.7, 0.9):
        LL.avalia(f'hinge, ganho {g}', am, monta_patch(ganho=g), detalhe=(g == 0.5))
