"""Searching the web and reading pages."""
import http.client
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import List, Optional

from bs4 import BeautifulSoup

from .. import documents, secrets

USER_AGENT = "llm-workstation/1.0"
TAVILY = "https://api.tavily.com/search"
WIKIPEDIA = "https://{}.wikipedia.org/w/api.php"
RESULTS = 6
TIMEOUT = 15
MAX_BYTES = 5 * 1024 * 1024
PAGE_CHARS = 8000
MAX_LINKS = 25
CLUTTER = ["script", "style", "noscript", "svg", "nav", "footer", "form", "iframe", "template"]
TURKISH = re.compile("[ğışçöüĞİŞÇÖÜ]")


class SearchBlocked(Exception):
    pass


def _fail(text: str) -> dict:
    return {"is_error": True, "text": text}


def _open(url: str, data: Optional[dict] = None, headers: Optional[dict] = None) -> bytes:
    body = json.dumps(data).encode() if data is not None else None
    extra = {"Content-Type": "application/json"} if body else {}
    request = urllib.request.Request(url, body, {"User-Agent": USER_AGENT, **extra, **(headers or {})})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read(MAX_BYTES)


# Search


def tavily(query: str, key: str) -> List[dict]:
    reply = json.loads(_open(TAVILY, {"query": query, "max_results": RESULTS}, {"Authorization": f"Bearer {key}"}))
    return [{"title": r["title"], "link": r["url"], "snippet": r["content"][:600]} for r in reply["results"]]


def _duckduckgo(query: str) -> List[dict]:
    page = _open(f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}")
    soup = BeautifulSoup(page.decode("utf-8", "ignore"), "html.parser")
    if soup.find(class_="anomaly-modal__modal"):
        raise SearchBlocked()
    results = []
    for item in soup.find_all(class_="result__body")[:RESULTS]:
        title, snippet = item.find("a", class_="result__a"), item.find(class_="result__snippet")
        if not title:
            continue
        link = urllib.parse.urljoin("https://duckduckgo.com", title.get("href", ""))
        target = urllib.parse.parse_qs(urllib.parse.urlsplit(link).query).get("uddg")  # links pass through a redirect
        results.append({
            "title": title.get_text(strip=True),
            "link": target[0] if target else link,
            "snippet": snippet.get_text(" ", strip=True) if snippet else "",
        })
    return results


def _wikipedia(query: str) -> List[dict]:
    language = "tr" if TURKISH.search(query) else "en"
    fields = {"action": "query", "list": "search", "srsearch": query, "srlimit": RESULTS, "format": "json"}
    reply = json.loads(_open(f"{WIKIPEDIA.format(language)}?{urllib.parse.urlencode(fields)}"))
    return [
        {
            "title": r["title"],
            "link": f"https://{language}.wikipedia.org/wiki/{urllib.parse.quote(r['title'].replace(' ', '_'))}",
            "snippet": BeautifulSoup(r["snippet"], "html.parser").get_text(),
        }
        for r in reply["query"]["search"]
    ]


def web_search(query: str) -> dict:
    query = str(query).strip()
    if not query:
        return _fail("Give the words to search for in query.")
    key = secrets.search_key()
    note = ""
    try:
        if key:
            results = tavily(query, key)
        else:
            try:
                results = _duckduckgo(query)
            except (SearchBlocked, OSError):
                results = _wikipedia(query)
                note = (
                    "The general web search is blocked right now, so these come from Wikipedia only. "
                    "Tell the user that adding a free Tavily key in Settings gives full web search.\n"
                )
    except urllib.error.HTTPError as err:
        if key and err.code in (401, 403):
            return _fail("The saved search key was refused. Tell the user to check it in Settings.")
        if key and err.code in (429, 432, 433):
            return _fail("The search key has reached its limit. Tell the user.")
        return _fail(f"Search failed: {err}")
    except (OSError, ValueError, KeyError) as err:
        return _fail(f"Search failed: {err}")
    if not results:
        return {"is_error": False, "text": f"{note}Nothing was found. Try other words."}
    return {"is_error": False, "text": note + json.dumps(results, ensure_ascii=False, indent=1)}


# Pages


def _connect_public(address, timeout=None, source_address=None):
    """Only the public internet. This app and its neighbours trust callers on their own network,
    so a page must not be able to send the model there. Runs for every redirect too."""
    host, port = address
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for *_, target in found:
        ip = ipaddress.ip_address(target[0].split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise OSError("this address is not on the public internet")
    error = OSError("no address found")
    for family, kind, protocol, _, target in found:
        connection = socket.socket(family, kind, protocol)
        connection.settimeout(timeout)
        try:
            connection.connect(target)  # the address checked above, not a second lookup
            return connection
        except OSError as err:
            connection.close()
            error = err
    raise error


class _Http(http.client.HTTPConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_public


class _Https(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_public


class _HttpHandler(urllib.request.HTTPHandler):
    def http_open(self, request):
        return self.do_open(_Http, request)


class _HttpsHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(_Https, request)


def _browser() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()  # build_opener would add file: and ftp:
    for handler in (
        _HttpHandler, _HttpsHandler, urllib.request.HTTPRedirectHandler,
        urllib.request.HTTPErrorProcessor, urllib.request.HTTPDefaultErrorHandler,
    ):
        opener.add_handler(handler())
    return opener


def _html_text(data: bytes, url: str) -> str:
    soup = BeautifulSoup(data, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for node in soup(CLUTTER):
        node.decompose()
    body = soup.find("main") or soup.find("article") or soup.body or soup
    lines = (" ".join(line.split()) for line in body.get_text("\n").splitlines())
    text = "\n".join(line for line in lines if line)
    links = {}
    for link in body.find_all("a", href=True):
        target, name = urllib.parse.urljoin(url, link["href"]).split("#")[0], link.get_text(" ", strip=True)
        if name and target.startswith("http") and target != url:
            links.setdefault(target, name[:80])
    listed = "\n".join(f"- {name}: {target}" for target, name in list(links.items())[:MAX_LINKS])
    return f"{title}\n\n{text}" + (f"\n\nLinks on this page:\n{listed}" if listed else "")


def fetch(url: str) -> tuple:
    """(content, type, final address) of a public address. Raises OSError or ValueError."""
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Only http and https pages can be read.")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain,*/*"})
    response = _browser().open(request, timeout=TIMEOUT)
    if response is None:
        raise ValueError("This page leads to an address that cannot be read.")
    with response:
        data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("This page is too large to read.")
        return data, response.headers.get_content_type(), response.geturl()


def read_web_page(url: str, start: int = 0) -> dict:
    url = str(url).strip()
    if "://" not in url:
        url = f"https://{url}"
    try:
        data, kind, final = fetch(url)
        if kind in ("text/html", "application/xhtml+xml"):
            text = _html_text(data, final)
        else:
            text = documents.extract("page.pdf" if kind == "application/pdf" else "page.txt", data)["text"]
    except urllib.error.HTTPError as err:
        return _fail(f"The site answered with an error: {err.code} {err.reason}")
    except (OSError, ValueError, http.client.HTTPException) as err:
        return _fail(f"Could not read this page: {err}")
    try:
        start = max(int(start or 0), 0)
    except (TypeError, ValueError):
        start = 0
    part = text[start : start + PAGE_CHARS]
    if not part.strip():
        return {"is_error": False, "text": "There is no text here. The page may need a browser to show its content."}
    end = start + len(part)
    more = f"\n\n(More follows. Call read_web_page again with start={end}.)" if end < len(text) else ""
    return {"is_error": False, "text": f"Content of {final}:\n\n{part}{more}"}
