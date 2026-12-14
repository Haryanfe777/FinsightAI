from __future__ import annotations


def get_remote_address(request) -> str:
    try:
        client = getattr(request, "client", None)
        if client is None:
            return "127.0.0.1"
        # client may be a tuple (host, port) or an object with .host
        host = getattr(client, "host", None)
        if host:
            return host
        if isinstance(client, (tuple, list)) and len(client) > 0:
            return client[0]
        return str(client)
    except Exception:
        return "127.0.0.1"
