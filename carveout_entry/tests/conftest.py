"""Exercise HTTP handlers in restricted runtimes that deny a localhost listener."""

from __future__ import annotations

import http.client
from http.server import ThreadingHTTPServer
import socket
import threading

import pytest


@pytest.fixture(scope="session", autouse=True)
def local_http_transport(request):
    """Use normal TCP whenever possible, otherwise serve the same HTTP bytes over socket pairs."""
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 0))
        except PermissionError:
            pass
        else:
            yield
            return

    reporter = request.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("Local TCP bind denied. HTTP handler tests use in-process socket pairs.")
    from carveout import web_api

    servers = {}
    tcp_connect = http.client.HTTPConnection.connect

    class SocketPairServer(ThreadingHTTPServer):
        def __init__(self, address, handler):
            if address != ("127.0.0.1", 0):
                raise PermissionError("Only local test servers support the in-process transport")
            super().__init__(address, handler, bind_and_activate=False)
            self.server_address = (address[0], 50000 + len(servers))
            self.server_name, self.server_port = self.server_address
            self.stopped = threading.Event()
            servers[self.server_address] = self

        def serve_forever(self, poll_interval=0.5):
            self.stopped.wait()

        def shutdown(self):
            self.stopped.set()
            self.server_close()

    def connect(client):
        server = servers.get((client.host, client.port))
        if server is None or server.stopped.is_set():
            return tcp_connect(client)
        client.sock, request = socket.socketpair()
        if client.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
            client.sock.settimeout(client.timeout)
        server.process_request(request, ("127.0.0.1", 0))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(web_api, "ThreadingHTTPServer", SocketPairServer)
        patch.setattr(http.client.HTTPConnection, "connect", connect)
        yield
