"""Download seguro de páginas e extração do texto visível (somente biblioteca padrão).

URLs vêm da notícia e da busca, ou seja, são dados não confiáveis: só HTTP(S) nas portas 80 e 443,
sem credenciais, sem endereços internos (conferidos a cada redirecionamento), com limite de tamanho,
tempo e respeito ao robots.txt. Limitação conhecida: o DNS pode mudar entre a conferência e a conexão.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

USER_AGENT = "InvestigAI/0.1 (projeto academico)"
MAX_BYTES = 1_500_000
TIMEOUT = 15
MAX_REDIRECTS = 4
TEXT_TYPES = ("text/html", "text/plain", "application/xhtml+xml")
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
_SKIP = {"script", "style", "noscript", "template", "svg", "iframe"}
_BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "blockquote"}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d])", re.I)


@dataclass(frozen=True, slots=True)
class Page:
    url: str
    final_url: str
    title: str = ""
    text: str = ""
    error: str | None = None


def check_url(url: str, resolve=socket.getaddrinfo) -> str | None:
    """Devolve o motivo do bloqueio, ou None se a URL pode ser aberta."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "url_invalida"
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return "url_invalida"
    if parts.username or parts.password or port not in {None, 80, 443}:
        return "url_bloqueada"
    try:
        addresses = {info[4][0] for info in resolve(parts.hostname, port or 443, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        return "dominio_nao_resolvido"
    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            return "endereco_interno_bloqueado"
    return None


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title: list[str] = []
        self.chunks: list[str] = []
        self._stack: list[tuple[str, bool]] = []  # (tag, está escondida)
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _BLOCK:
            self.chunks.append("\n")
        if tag in _VOID:
            return
        attributes = dict(attrs)
        hidden = bool(self._stack and self._stack[-1][1]) or tag in _SKIP or "hidden" in attributes \
            or bool(_HIDDEN_STYLE.search(attributes.get("style") or ""))
        self._stack.append((tag, hidden))
        self._in_title = tag == "title"

    def handle_endtag(self, tag):
        if tag in _BLOCK:
            self.chunks.append("\n")
        if tag == "title":
            self._in_title = False
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data):
        if self._in_title:
            self.title.append(data)
        elif not (self._stack and self._stack[-1][1]):
            self.chunks.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """(título, texto visível)."""
    parser = _Text()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.chunks).split("\n"))
    return " ".join("".join(parser.title).split()), "\n".join(line for line in lines if line)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class WebFetcher:
    def __init__(self, resolve=socket.getaddrinfo, opener=None):
        self._resolve = resolve
        self._opener = opener or build_opener(_NoRedirect)
        self._robots: dict[str, RobotFileParser | None] = {}

    def _open(self, url: str):
        return self._opener.open(Request(url, headers={"User-Agent": USER_AGENT}), timeout=TIMEOUT)

    def _allowed_by_robots(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rules = None
            try:
                with self._open(origin + "/robots.txt") as response:
                    rules = RobotFileParser()
                    rules.parse(response.read(200_000).decode("utf-8", "replace").splitlines())
            except (OSError, ValueError):
                rules = None  # sem robots.txt legível: segue
            self._robots[origin] = rules
        rules = self._robots[origin]
        return rules is None or rules.can_fetch(USER_AGENT, url)

    def fetch(self, url: str) -> Page:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            blocked = check_url(current, self._resolve)
            if blocked:
                return Page(url, current, error=blocked)
            if not self._allowed_by_robots(current):
                return Page(url, current, error="bloqueado_por_robots")
            try:
                with self._open(current) as response:
                    kind = response.headers.get_content_type()
                    if kind not in TEXT_TYPES:
                        return Page(url, current, error=f"tipo_nao_suportado ({kind})")
                    body = response.read(MAX_BYTES + 1)[:MAX_BYTES]
                    charset = response.headers.get_content_charset()
            except HTTPError as exc:
                location = exc.headers.get("Location") if exc.headers else None
                if 300 <= exc.code < 400 and location:
                    current = urljoin(current, location)
                    continue
                return Page(url, current, error=f"http_{exc.code}")
            except (URLError, OSError, ValueError) as exc:
                return Page(url, current, error=f"erro_de_rede ({type(exc).__name__})")
            except Exception as exc:  # http.client levanta exceções fora de OSError
                return Page(url, current, error=f"erro_de_rede ({type(exc).__name__})")
            if not charset:
                found = re.search(rb"charset=[\"']?([\w-]+)", body[:3000], re.I)
                charset = found.group(1).decode("ascii") if found else "utf-8"
            try:
                raw = body.decode(charset, "replace")
            except LookupError:
                raw = body.decode("utf-8", "replace")
            title, text = ("", raw) if kind == "text/plain" else html_to_text(raw)
            if not text.strip():
                return Page(url, current, title=title, error="pagina_sem_texto_visivel")
            return Page(url, current, title=title, text=text)
        return Page(url, current, error="redirecionamentos_demais")
