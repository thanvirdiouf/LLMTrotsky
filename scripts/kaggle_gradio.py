"""Local-only Gradio notebook client for the private Qwen preview."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'training/kaggle_cli/ghost_9b_interactive_v1/interactive.ipynb'
SHA = '54cad54b29032464d3d27af0b5807ea6865901ba7e030bc7ca385ecfc0ffa99a'
LINK = 'https://www.kaggle.com/code/thanvirdiouf/trotsky-9b-interactive/edit'
HOST = 'kkb-production.jupyter-proxy.kaggle.net'


def server_url(value):
    url = value.strip().rstrip('/')
    if not re.fullmatch(r'https://' + re.escape(HOST) + r'/k/[\w-]+/[\w~-][\w.~-]*/proxy', url, re.ASCII):
        raise ValueError('Expected the Kaggle VS Code compatible URL')
    return url


def setup_cells():
    data = NOTEBOOK.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Interactive notebook changed')
    return [''.join(c['source']) for c in json.loads(data)['cells'][1:3]]


def question_cell(message):
    # Only a JSON string literal is variable. Do not execute model output.
    return 'print("TURN " + json.dumps(ask(' + json.dumps(message) + ')))'


class Kernel:
    def __init__(self, url):
        import requests
        self.http = requests.Session()
        self.http.trust_env = False
        self.url = server_url(url) + '/api/kernels'
        self.id = None
        self.timer = threading.Timer(45 * 60, self.close)
        self.timer.daemon = True

    def start(self):
        cells = setup_cells()
        response = self.http.post(self.url, json={}, timeout=40, allow_redirects=False)
        if response.status_code != 201:
            raise RuntimeError('Kernel creation failed')
        kid = response.json()['id']
        if not re.fullmatch('[a-zA-Z0-9_-]+', kid):
            raise ValueError('Invalid kernel identifier')
        self.id = kid
        self.timer.start()
        self.execute(cells[0], 660)
        if 'TROTSKY_READY' not in self.execute(cells[1], 900).splitlines():
            raise RuntimeError('Worker unavailable')

    def close(self):
        self.timer.cancel()
        kid, self.id = self.id, None
        if kid:
            try:
                res = self.http.delete(self.url + '/' + kid, timeout=10, allow_redirects=False)
                return res.status_code in (204, 404)
            except Exception:
                return False
            finally:
                self.http.close()
        return False

    def execute(self, code, timeout):
        import websocket
        if not self.id:
            raise RuntimeError('Session ended')
        mid, sid = uuid.uuid4().hex, uuid.uuid4().hex
        url = self.url.replace('https://', 'wss://') + '/' + self.id + '/channels?session_id=' + sid
        ws = websocket.create_connection(url, timeout=30, redirect_limit=0, suppress_origin=True)
        try:
            header = dict(msg_id=mid, session=sid, username='preview', msg_type='execute_request',
                          version='5.3', date=datetime.now(timezone.utc).isoformat())
            content = dict(code=code, silent=False, store_history=False, user_expressions={},
                           allow_stdin=False, stop_on_error=True)
            ws.send(json.dumps(dict(header=header, parent_header={}, metadata={}, channel='shell',
                                    content=content, buffers=[])))
            deadline = time.monotonic() + timeout
            output, done, idle = '', False, False
            while not (done and idle):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                ws.settimeout(remaining)
                msg = json.loads(ws.recv())
                if msg['parent_header'].get('msg_id') != mid:
                    continue
                kind, body = msg['header']['msg_type'], msg['content']
                if kind == 'execute_reply':
                    if body['status'] != 'ok':
                        raise RuntimeError('Notebook execution failed')
                    done = True
                elif kind == 'status' and body['execution_state'] == 'idle':
                    idle = True
                elif kind == 'stream' and body['name'] == 'stdout':
                    output = (output + body['text'])[-65536:]
            return output
        finally:
            ws.close()

    def ask(self, text):
        lines = self.execute(question_cell(text), 180).splitlines()
        answer, = [json.loads(line[5:]) for line in lines if line.startswith('TURN ')]
        return answer


def connect(url, kernel):
    if kernel and kernel.id:
        return '', kernel, 'Already connected. Disconnect first.'
    try:
        kernel = Kernel(url)
    except ValueError:
        return '', None, 'Use the VS Code compatible URL from Kaggle Jupyter Server.'
    try:
        kernel.start()
    except Exception:
        kernel.close()
        return '', None, 'Setup failed. Check the T4 session and its URL. End the session if unused.'
    return '', kernel, 'Ready. Ten messages maximum. The client requests kernel shutdown after 45 minutes.'


def respond(text, history, kernel):
    text = text.strip()
    if not kernel or not kernel.id:
        return text, history, 'Connect to an active Kaggle session first.'
    if not text or len(text) > 4000 or text == '/quit':
        return text, history, 'Use 1–4000 characters. Use Disconnect to finish.'
    try:
        answer = kernel.ask(text)
    except Exception:
        kernel.close()
        return text, history, 'Connection failed. Stop the Kaggle session before reconnecting.'
    if text == '/reset' and answer == 'Conversation cleared.':
        return '', [], 'Conversation cleared.'
    if not answer.startswith('Trotsky> '):
        return text, history, answer
    return '', history + [dict(role='user', content=text),
                           dict(role='assistant', content=answer[9:])], 'Ready.'


def disconnect(kernel):
    closed = kernel and kernel.close()
    status = 'Kernel closed.' if closed else 'Kernel shutdown unconfirmed.'
    return None, [], '', status + ' End your GPU session in Kaggle.'


def app():
    import gradio as gr
    with gr.Blocks(title='Trotsky’s ghost', analytics_enabled=False) as ui:
        state = gr.State(None, delete_callback=lambda k: k and k.close())
        gr.Markdown('''# Trotsky’s ghost
A fictional present-day conversation · Qwen3.5-9B · Historical details can be wrong.''')
        gr.Markdown(f'''[Open your private notebook]({LINK}) and start a T4 session with internet.
Select **Run → Kaggle Jupyter Server**. Copy the **VS Code compatible URL** below.
Keep it secret. Leave the notebook cells unrun. Setup may take several minutes.''')
        with gr.Row():
            url = gr.Textbox(type='password', label='Kaggle session URL', scale=4)
            start = gr.Button('Connect', variant='primary')
        status = gr.Textbox(value='Disconnected. End the Kaggle session when finished.',
                            show_label=False, interactive=False)
        history = gr.Chatbot(height=360, show_label=False, render_markdown=False,
                             allow_tags=False, buttons=[], placeholder='Ask a question or challenge an idea.')
        with gr.Row():
            text = gr.Textbox(placeholder='Write a message…', show_label=False, scale=5)
            send = gr.Button('Send', variant='primary')
        with gr.Row():
            reset = gr.Button('Clear conversation')
            stop = gr.Button('Disconnect')
        opts = dict(concurrency_id='gpu', concurrency_limit=1, api_visibility='private')
        start.click(connect, [url, state], [url, state, status], **opts)
        gr.on([text.submit, send.click], respond, [text, history, state], [text, history, status], **opts)
        reset.click(lambda h, k: respond('/reset', h, k), [history, state], [text, history, status], **opts)
        stop.click(disconnect, [state], [state, history, text, status], **opts)
    return ui


if __name__ == '__main__':
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
    app().launch(server_name='127.0.0.1', server_port=7860, share=False, show_error=False,
                 blocked_paths=[str(ROOT)], footer_links=[], enable_monitoring=False, run_history=False)
