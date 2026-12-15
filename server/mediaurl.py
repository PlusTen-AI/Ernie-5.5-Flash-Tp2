"""Media URLs of chat requests — one fetch for every model's server/media.py (stdlib only, no side effects): a data: URL
(base64 or percent-encoded) is decoded; an http(s):// URL is fetched when server.fetch_urls is on (main.py sets URLS on
the head), reaching only public addresses — the host's every address must be global (no loopback, private,
link-local, reserved), a redirect is checked the same way before it is followed — with the caller's size cap (the
Content-Length and the bytes read) and a deadline from connect to the last byte (a slow server holds a media worker
that long at most). Errors are the caller's error class (a ValueError: the HTTP front's 400)."""
import base64
import ipaddress
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

URLS = True  # server.fetch_urls (main.py; true = http(s) fetched, false = data: URLs only)


def _check(url, err):
    """the URL is http(s) and its host has only public addresses"""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise err(f"media URL must be http(s) or data:, got {url[:80]!r}")
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                                                        proto=socket.IPPROTO_TCP)}
    except OSError as e:
        raise err(f"fetching {url[:80]!r}: {e}") from None
    if not addrs or any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs):
        raise err(f"fetching {url[:80]!r}: the host is not a public address")


def _redirects(err):
    class NoPrivateRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            _check(newurl, err)
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    return NoPrivateRedirects


def get(url, cap, timeout, what="media", ua="plus-engine", err=ValueError):
    """url (data: or http(s)://) → its bytes, at most cap; an http(s) fetch over in timeout seconds (connect to last
    byte). what names the item in the messages ("image", "media"); err: the caller's error class."""
    if not isinstance(url, str) or not url:
        raise err(f"a {what} part needs a url")
    if url[:5].lower() == "data:":
        head, sep, payload = url[5:].partition(",")
        if not sep:
            raise err("malformed data: URL")
        if head.lower().endswith(";base64"):
            if len(payload) // 4 * 3 > cap + 3:
                raise err(f"{what} is larger than {cap} bytes")
            try:
                data = base64.b64decode(payload)
            except ValueError as e:
                raise err(f"data: URL: {e}") from None
        else:
            data = urllib.parse.unquote_to_bytes(payload)
        if len(data) > cap:
            raise err(f"{what} is larger than {cap} bytes")
        return data
    if url[:7].lower() != "http://" and url[:8].lower() != "https://":
        raise err(f"media URL must be http(s) or data:, got {url[:80]!r}" if URLS else
                  "media URLs must be data: URLs")
    if not URLS:
        raise err("this server does not fetch media URLs (server.fetch_urls); send the file as a data: URL")
    _check(url, err)
    opener = urllib.request.build_opener(_redirects(err))
    deadline, buf = time.monotonic() + timeout, bytearray()
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": ua}), timeout=timeout) as r:
            if int(r.headers.get("Content-Length") or 0) > cap:
                raise err(f"{what} is larger than {cap} bytes")
            while chunk := r.read(1 << 20):
                buf += chunk
                if len(buf) > cap:
                    raise err(f"{what} is larger than {cap} bytes")
                if time.monotonic() > deadline:
                    raise err(f"fetching {url[:80]!r}: over {timeout:g} s")
    except err:
        raise
    except urllib.error.HTTPError as e:
        raise err(f"fetching {url[:80]!r}: HTTP {e.code}") from None
    except Exception as e:
        raise err(f"fetching {url[:80]!r}: {e}") from None
    return bytes(buf)
