# -*- coding: utf-8 -*-
"""Teste de Camera.get_latest contra a fila do V4L2, com uma camera falsa em tempo real.
Camera falsa: captura um quadro a cada 33 ms (30 fps) enquanto ha buffer livre (4, como o V4L2); read() entrega o MAIS ANTIGO e bloqueia se vazio.
Consumidor lento (60 ms de processamento por quadro, como a visao do carro). Erro do carimbo = carimbo que o controle usa - instante verdadeiro da captura.
 1. get_image (cap.read, carimbo = antes do read, como o main.py fazia): a fila enche, o carimbo erra ~100-130 ms e o erro varia de quadro para quadro.
 2. get_latest (carimbo = chegada do quadro): o erro cai a poucos ms, sem quadro repetido nem fora de ordem.
Rodar de veiculo_real/analise:  python testa_camera_fila.py"""
import os
import sys
import threading
import time
from collections import deque

import numpy as np

import importlib.util
import types

# o venv do simulador nao tem cv2 e o fva_car/__init__ puxa o hardware: cv2 de mentira e o camera.py carregado direto do arquivo
cv2 = types.ModuleType('cv2')
cv2.__getattr__ = lambda nome: (lambda *a, **k: 0)   # qualquer cv2.X vira uma funcao que nao faz nada (constantes viram argumentos sem uso)
sys.modules['cv2'] = cv2
_spec = importlib.util.spec_from_file_location('camera_sob_teste', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fva_car', 'camera.py'))
camera = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(camera)

PERIODO, N_BUF, PROC = 1 / 30, 4, 0.060


class CapFalsa:
    """O quadro e um array [[n]] com o numero n do quadro; capt[n] e o instante em que foi capturado."""

    def __init__(self):
        self.fila, self.cv, self.parar, self.n, self.capt = deque(), threading.Condition(), False, 0, {}
        threading.Thread(target=self._produz, daemon=True).start()

    def _produz(self):
        while not self.parar:
            time.sleep(PERIODO)
            with self.cv:
                if len(self.fila) < N_BUF:   # sem buffer livre o driver nao captura
                    self.n += 1
                    self.capt[self.n] = time.monotonic()
                    self.fila.append(self.n)
                    self.cv.notify_all()

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def get(self, *a):
        return -1

    def read(self):
        with self.cv:
            self.cv.wait_for(lambda: self.fila or self.parar, 1.0)
            if not self.fila:
                return False, None
            return True, np.array([[self.fila.popleft()]])

    def release(self):
        self.parar = True


def erros(cap, pega, n=60):
    # pega() -> (quadro, carimbo); devolve o erro do carimbo de cada quadro e os numeros dos quadros
    e, nums = [], []
    for _ in range(n):
        f, t = pega()
        e.append(t - cap.capt[int(f[0, 0])])
        nums.append(int(f[0, 0]))
        time.sleep(PROC)
    return np.array(e), nums


def resumo(e):
    return f"mediana {1e3 * np.median(e):.0f} ms, p10-p90 {1e3 * np.percentile(e, 10):.0f}-{1e3 * np.percentile(e, 90):.0f} ms"


if __name__ == '__main__':
    cap = CapFalsa()
    cv2.VideoCapture = lambda *a, **k: cap
    cam = camera.Camera(cam_index=0)
    time.sleep(0.5)

    def direto():
        t0 = time.monotonic()   # o carimbo que o main.py usava: antes do read
        return cam.cap.read()[1], t0
    e1, _ = erros(cap, direto)
    print(f"1. get_image (carimbo antes do read), consumidor de {1e3 * PROC:.0f} ms: erro do carimbo {resumo(e1)}")
    assert np.median(e1) > 0.100, "a camera falsa nao reproduz a fila: o teste nao enxerga o problema"

    e2, nums = erros(cap, cam.get_latest)
    print(f"2. get_latest, mesmo consumidor: erro do carimbo {resumo(e2)}; quadros pulados entre leituras: {np.mean(np.diff(nums)) - 1:.1f} em media")
    assert np.median(e2) < 0.015 and np.percentile(e2, 90) < 0.040, "o carimbo do get_latest errou"
    assert all(np.diff(nums) > 0), "quadro repetido ou fora de ordem"
    cam.close()
    print('OK')
