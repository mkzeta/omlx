"""The cluster worker patches HTTPServer.server_bind to skip getfqdn."""

import http.server
import socket

from omlx.utils.network import patch_http_server_bind_no_getfqdn


def _boom(*args, **kwargs):
    raise AssertionError("socket.getfqdn must not be called by server_bind")


def test_server_bind_patch_skips_getfqdn(monkeypatch):
    original = http.server.HTTPServer.server_bind
    # Restore the stdlib method even though the patch below replaces it.
    monkeypatch.setattr(http.server.HTTPServer, "server_bind", original)
    monkeypatch.setattr(socket, "getfqdn", _boom)

    patch_http_server_bind_no_getfqdn()

    server = http.server.HTTPServer(
        ("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler
    )
    try:
        assert server.server_name == "127.0.0.1"
        assert server.server_port == server.server_address[1]
    finally:
        server.server_close()


def test_patch_is_idempotent_and_covers_threading_server(monkeypatch):
    original = http.server.HTTPServer.server_bind
    monkeypatch.setattr(http.server.HTTPServer, "server_bind", original)
    monkeypatch.setattr(socket, "getfqdn", _boom)

    patch_http_server_bind_no_getfqdn()
    patch_http_server_bind_no_getfqdn()

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler
    )
    try:
        assert server.server_name == "127.0.0.1"
    finally:
        server.server_close()
