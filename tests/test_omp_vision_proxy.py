"""Deterministic tests for scripts/omp_vision_proxy.py; no model, GPU, or network is required."""
import http.client
import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import unittest

spec = importlib.util.spec_from_file_location(
    'omp_vision_proxy', Path(__file__).resolve().parents[1] / 'scripts/omp_vision_proxy.py')
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)

EVENTS = 6
GAP = 0.2


class FakeUpstream(BaseHTTPRequestHandler):
    """llama-server stand-in: chunked SSE like cpp-httplib, plus a Content-Length endpoint."""
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length') or 0))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        for i in range(EVENTS):
            data = f'data: {{"i": {i}}}\n\n'.encode()
            self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')
            self.wfile.flush()
            time.sleep(GAP)
        self.wfile.write(b'0\r\n\r\n')
        self.wfile.flush()


def serve(handler):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class ProxyRelay(unittest.TestCase):
    def setUp(self):
        self.upstream = serve(FakeUpstream)
        self.orig = (proxy.UP_HOST, proxy.UP_PORT)
        proxy.UP_HOST, proxy.UP_PORT = '127.0.0.1', self.upstream.server_address[1]
        self.proxy = serve(proxy.Handler)

    def tearDown(self):
        proxy.UP_HOST, proxy.UP_PORT = self.orig
        for srv in (self.proxy, self.upstream):
            srv.shutdown()
            srv.server_close()

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.proxy.server_address[1], timeout=10)
        conn.request(method, path, body=body, headers={'Content-Type': 'application/json'})
        return conn, conn.getresponse()

    def test_sse_events_reach_client_as_upstream_sends_them(self):
        start = time.monotonic()
        conn, resp = self.request('POST', '/v1/chat/completions', b'{"stream": true}')
        arrivals, buf = [], b''
        while chunk := resp.read1(65536):
            buf += chunk
            while b'\n\n' in buf:
                _, buf = buf.split(b'\n\n', 1)
                arrivals.append(time.monotonic() - start)
        conn.close()
        self.assertEqual(len(arrivals), EVENTS)
        # The upstream needs EVENTS * GAP seconds to finish. A buffering relay
        # delivers everything at the end; a streaming one delivers the first
        # event right away.
        self.assertLess(arrivals[0], GAP * EVENTS / 2)
        self.assertGreater(arrivals[-1] - arrivals[0], GAP * (EVENTS - 2))

    def test_content_length_response_passes_through(self):
        conn, resp = self.request('GET', '/health')
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.read(), b'{"status":"ok"}')
        conn.close()



class RewriteResponsesBody(unittest.TestCase):
    def test_image_in_tool_output_moves_to_user_message(self):
        import json
        body = json.dumps({"input": [
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_text", "text": "đã đọc ảnh"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}]}).encode()
        new, moved = proxy.rewrite_responses_body(body)
        self.assertEqual(moved, 1)
        items = json.loads(new)["input"]
        self.assertEqual(items[0]["output"], "đã đọc ảnh")
        self.assertEqual(items[1]["role"], "user")
        self.assertEqual(items[1]["content"][1], {"type": "input_image", "image_url": "data:image/png;base64,AAAA",
                                                  "detail": "auto"})

    def test_text_only_body_unchanged(self):
        body = b'{"input": [{"type": "function_call_output", "call_id": "c1", "output": "ok"}]}'
        self.assertEqual(proxy.rewrite_responses_body(body), (body, 0))
        self.assertEqual(proxy.rewrite_responses_body(b"not json"), (b"not json", 0))


if __name__ == '__main__':
    unittest.main()
