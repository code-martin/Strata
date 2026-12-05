#!/usr/bin/env python3
"""Local Chrome headless MCP server for web_search and web_fetch (zero GPU, zero idle RAM).

Speaks MCP JSON-RPC 2.0 (one JSON line per message) over stdin/stdout for Strata serve/mcp.py.
Spawns local Google Chrome (--headless=new --disable-gpu --dump-dom) only on demand per tool call.
"""
from __future__ import annotations

import base64
import html as html_mod
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
from html.parser import HTMLParser

CHROME_CANDIDATES = [
    os.environ.get("STRATA_CHROME_PATH", ""),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
]


def find_chrome() -> str:
    for p in CHROME_CANDIDATES:
        if p and os.path.isfile(p):
            return p
    raise RuntimeError("Google Chrome not found; set STRATA_CHROME_PATH")


def chrome_dump_dom(url: str, budget_ms: int = 5000, timeout_s: int = 25) -> str:
    chrome = find_chrome()
    with tempfile.TemporaryDirectory(prefix="strata-chrome-") as td:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={td}",
            "--disable-extensions",
            "--disable-background-networking",
            "--no-first-run",
            "--no-default-browser-check",
            "--dump-dom",
            url,
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    if res.returncode != 0 and not res.stdout.strip():
        raise RuntimeError(f"Chrome exited {res.returncode}: {res.stderr.strip()[:200]}")
    return res.stdout


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote"}

    def __init__(self):
        super().__init__()
        self._skip = 0
        self._out: list[str] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self.SKIP:
            self._skip += 1
        elif self._skip == 0 and t in self.BLOCK:
            self._out.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self.SKIP and self._skip > 0:
            self._skip -= 1
        elif self._skip == 0 and t in self.BLOCK:
            self._out.append("\n")

    def handle_data(self, data):
        if self._skip == 0:
            self._out.append(data)

    def text(self) -> str:
        raw = "".join(self._out)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def html_to_text(doc: str) -> str:
    p = _TextExtractor()
    p.feed(doc)
    return p.text()


def strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def parse_brave(doc: str, max_results: int) -> list[dict]:
    results = []
    # Match result blocks containing web links and titles
    for m in re.finditer(r'<div[^>]*data-type="web"[^>]*>(.*?)(?=<div[^>]*data-type="|$)', doc, re.S):
        blk = m.group(1)
        lm = re.search(r'<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', blk, re.S)
        if not lm:
            continue
        url = html_mod.unescape(lm.group(1))
        if "search.brave.com" in url:
            continue
        tm = re.search(r'class="[^"]*(?:title|snippet-title)[^"]*"[^>]*>(.*?)</', blk, re.S)
        title = strip_tags(tm.group(1)) if tm else strip_tags(lm.group(2))
        dm = re.search(r'class="[^"]*(?:snippet-description|content|generic-snippet)[^"]*"[^>]*>(.*?)</(?:div|p)>', blk, re.S)
        snippet = strip_tags(dm.group(1)) if dm else ""
        if title and url:
            results.append({"title": title[:200], "url": url, "snippet": snippet[:400]})
            if len(results) >= max_results:
                break
    return results


def decode_bing_url(url: str) -> str:
    if "bing.com/ck/a" in url:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        u = (qs.get("u") or [""])[0]
        if u.startswith("a1") and len(u) > 2:
            raw = u[2:] + "=" * (-len(u[2:]) % 4)
            try:
                return base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8", "ignore")
            except Exception:
                pass
    return url


def parse_bing(doc: str, max_results: int) -> list[dict]:
    results = []
    for m in re.finditer(r'<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>(.*?)</li>', doc, re.S):
        blk = m.group(1)
        lm = re.search(r'<h2[^>]*>.*?<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>', blk, re.S)
        if not lm:
            continue
        url = decode_bing_url(html_mod.unescape(lm.group(1)))
        title = strip_tags(lm.group(2))
        pm = re.search(r'<p[^>]*>(.*?)</p>', blk, re.S)
        snippet = strip_tags(pm.group(1)) if pm else ""
        if title and url:
            results.append({"title": title[:200], "url": url, "snippet": snippet[:400]})
            if len(results) >= max_results:
                break
    return results


def do_web_search(query: str, max_results: int = 6) -> str:
    q = urllib.parse.quote_plus(query.strip())
    max_results = max(1, min(10, int(max_results)))
    errors = []
    for engine, url, parser in [
        ("Bing", f"https://www.bing.com/search?q={q}", parse_bing),
        ("Brave", f"https://search.brave.com/search?q={q}", parse_brave),
    ]:
        try:
            dom = chrome_dump_dom(url, budget_ms=6000, timeout_s=25)
            items = parser(dom, max_results)
            if items:
                lines = [f"Search results ({engine}) for: {query}\n"]
                for i, it in enumerate(items, 1):
                    lines.append(f"{i}. {it['title']}\n   URL: {it['url']}")
                    if it["snippet"]:
                        lines.append(f"   {it['snippet']}")
                return "\n".join(lines)
            low = dom.lower()
            if "captcha" in low or "verify you are human" in low or "challenge-platform" in low:
                errors.append(f"{engine}: blocked by CAPTCHA/anti-bot check")
            else:
                errors.append(f"{engine}: no parsed results (dom={len(dom)} B)")
        except Exception as e:
            errors.append(f"{engine}: {e}")
    return "Web search returned no results. Details: " + "; ".join(errors)


def do_web_fetch(url: str, max_chars: int = 12000) -> str:
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"
    max_chars = max(500, min(30000, int(max_chars)))
    dom = chrome_dump_dom(url, budget_ms=7000, timeout_s=30)
    text = html_to_text(dom)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [truncated]"
    return text or "(empty page)"


TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web using local headless Google Chrome and return titles, URLs, and snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Maximum results (1-10, default 6)", "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": "Open a web page in local headless Google Chrome (renders JavaScript) and return its readable text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full http:// or https:// URL"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 12000)", "default": 12000},
            },
            "required": ["url"],
        },
    },
]


def send(msg: dict):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle(req: dict):
    method = req.get("method")
    rid = req.get("id")
    params = req.get("params") or {}
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "local-chrome-search", "version": "1.0.0"},
            },
        })
    elif method == "notifications/initialized":
        return
    elif method == "ping":
        if rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "web_search":
                out = do_web_search(str(args.get("query", "")), int(args.get("max_results", 6)))
            elif name == "web_fetch":
                out = do_web_fetch(str(args.get("url", "")), int(args.get("max_chars", 12000)))
            else:
                raise ValueError(f"unknown tool: {name}")
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": out}], "isError": False},
            })
        except Exception as e:
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True},
            })
    elif rid is not None:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}})


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--test-search":
        print(do_web_search(" ".join(sys.argv[2:]), 5))
        return
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if isinstance(req, dict):
            handle(req)


if __name__ == "__main__":
    main()
