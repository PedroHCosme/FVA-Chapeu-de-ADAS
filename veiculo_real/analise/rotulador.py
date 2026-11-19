# -*- coding: utf-8 -*-
"""Ferramenta de rotulos para a visao (fita e cones). Rodar de veiculo_real/analise:
    python rotulador.py monta     sorteia ~300 quadros dos logs reais e guarda as PROPOSTAS do detector atual em rotulos/manifesto.json
    python rotulador.py           abre http://localhost:8765  (os rotulos sao gravados em rotulos/rotulos.json a cada clique)
O detector propoe; voce corrige (o que ele acertou nao precisa de clique). Teclas e modos: botao ? na pagina, ou rotulador.html.
Esquema de cada quadro em rotulos.json: feito, descartado, sem_fita, fp{indice_da_proposta: 1 porta|2 tenis/pessoa|3 outro},
add[{cor,u,v}] (cones que o detector perdeu, u,v = pe do cone), fita[[u,v]...] (linha central, de perto para longe), amostras[{u,v,classe}].
"""
import json
import os
import random
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
ROXO = AQUI.parent / 'tools' / 'experimentos' / 'roxo'
PASTA = AQUI / 'rotulos'
MANIFESTO, ROTULOS = PASTA / 'manifesto.json', PASTA / 'rotulos.json'
POR_CORRIDA = 10   # quadros por corrida (~31 corridas -> ~300)
PORTA = 8765
trava = threading.Lock()


def monta():
    import compara_controle as C   # carrega o main.py do disco (visao) e o leitor de quadros
    m = C.carrega((C.REAL / 'main.py').read_text(encoding='utf-8'), 'main_disco')
    rng = random.Random(0)
    itens = []
    for pasta in sorted(p for p in ROXO.iterdir() if (p / 'quadros').is_dir()):
        arqs = [f for f in sorted((pasta / 'quadros').glob('*.png')) if f.stat().st_size > 0]
        # uma fatia de tempo por quadro, sorteado dentro dela: cobre a corrida toda sem pegar vizinhos quase iguais
        for fatia in np.array_split(np.arange(len(arqs)), POR_CORRIDA) if arqs else []:
            for k in rng.sample(list(fatia), len(fatia)):
                try:
                    img = C.carrega_bgr(str(arqs[k]))
                except Exception:
                    continue   # quadro corrompido
                if img.shape != (480, 640, 3) or img.std() < 8:
                    continue
                uu, vv = m._pixels_amarelos(img)
                passo = len(uu) // 150 + 1
                itens.append(dict(
                    id=f'{pasta.name}/{arqs[k].name}', run=pasta.name, t=float(arqs[k].stem[7:]),
                    cones=[dict(cor=c['cor'], u=float(c['u']), v_pe=float(c['v_pe']), u0=int(c['u0']), v0=int(c['v0']), largura=int(c['largura']), altura=int(c['altura']))
                           for c in m.detecta_cones(img)],
                    fita_px=[[int(a), int(b)] for a, b in zip(uu[::passo], vv[::passo])]))
                break
        print(pasta.name, flush=True)
    rng.shuffle(itens)   # ordem embaralhada: nao rotula 10 quadros iguais seguidos
    PASTA.mkdir(exist_ok=True)
    MANIFESTO.write_text(json.dumps(itens, separators=(',', ':')), encoding='utf-8')
    print(len(itens), 'quadros em', MANIFESTO)


class Servidor(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'   # com 1.0 o servidor fecha a conexao logo apos escrever e, no Windows, o fim de respostas grandes se perde

    def log_message(self, *a):
        pass

    def _envia(self, corpo, tipo, codigo=200):
        self.send_response(codigo)
        self.send_header('Content-Type', tipo)
        self.send_header('Content-Length', str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        p = urllib.parse.unquote(self.path.split('?')[0])
        if p == '/':
            self._envia((AQUI / 'rotulador.html').read_bytes(), 'text/html; charset=utf-8')
        elif p == '/manifesto.json':
            self._envia(MANIFESTO.read_bytes(), 'application/json')
        elif p == '/rotulos.json':
            self._envia(ROTULOS.read_bytes() if ROTULOS.exists() else b'{}', 'application/json')
        elif p.startswith('/img/'):
            run, _, arq = p[5:].partition('/')
            f = ROXO / run / 'quadros' / arq
            if '..' in p or not f.is_file():
                return self._envia(b'', 'text/plain', 404)
            self._envia(f.read_bytes(), 'image/png')
        else:
            self._envia(b'', 'text/plain', 404)

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        with trava:
            todos = json.loads(ROTULOS.read_text(encoding='utf-8')) if ROTULOS.exists() else {}
            todos[corpo['id']] = corpo['rotulo']
            tmp = ROTULOS.with_suffix('.tmp')
            tmp.write_text(json.dumps(todos), encoding='utf-8')
            os.replace(tmp, ROTULOS)
        self._envia(b'{}', 'application/json')


if __name__ == '__main__':
    if sys.argv[1:] == ['monta']:
        monta()
    else:
        if not MANIFESTO.exists():
            sys.exit('rode antes: python rotulador.py monta')
        print(f'http://localhost:{PORTA}  (Ctrl+C para parar)')
        ThreadingHTTPServer(('127.0.0.1', PORTA), Servidor).serve_forever()
