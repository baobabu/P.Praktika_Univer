"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Воспроизводимые лексические признаки URL без сетевых обращений.
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit, urlunsplit

import numpy as np

FEATURE_VERSION = "url-lexical-v1"
SUSPICIOUS_WORDS = (
    "login", "signin", "verify", "secure", "account", "update", "password",
    "confirm", "bank", "payment", "wallet", "recover", "auth", "support",
)


def normalize_url(value: str) -> str:
    """Проверить синтаксис без загрузки страницы и разрешения имени узла."""
    if not isinstance(value, str):
        raise ValueError("URL должен быть строкой.")
    value = value.strip()
    if not value:
        raise ValueError("Введите URL для анализа.")
    if len(value) > 8192:
        raise ValueError("URL превышает 8192 символа.")
    if any(ord(c) < 33 or ord(c) == 127 for c in value):
        raise ValueError("URL не должен содержать пробелы или управляющие символы.")
    if "\\" in value:
        raise ValueError("Обратная косая черта в URL не поддерживается.")
    if "://" not in value:
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value) and not re.match(r"^[^/:]+:\d+(?:/|$)", value):
            raise ValueError("Поддерживаются только http и https.")
        value = "https://" + value
    try:
        parts = urlsplit(value)
        if parts.scheme.lower() not in {"http", "https"}:
            raise ValueError("Поддерживаются только http и https.")
        if parts.username is not None or parts.password is not None:
            raise ValueError("URL со встроенными учетными данными не поддерживаются.")
        host = parts.hostname
        if not host:
            raise ValueError("В URL отсутствует имя узла.")
        port = parts.port
        host = host.rstrip(".").lower()
        try:
            address = ipaddress.ip_address(host)
            ascii_host = "[" + host + "]" if address.version == 6 else host
        except ValueError:
            ascii_host = host.encode("idna").decode("ascii")
            if len(ascii_host) > 253 or "." not in ascii_host:
                raise ValueError("Укажите полное доменное имя или IP-адрес.")
            labels = ascii_host.split(".")
            if any(not x or len(x) > 63 or not re.fullmatch(r"[a-z0-9-]+", x) or x.startswith("-") or x.endswith("-") for x in labels):
                raise ValueError("Некорректное доменное имя.")
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("Некорректный номер порта.")
        netloc = ascii_host + (":" + str(port) if port is not None else "")
        return urlunsplit((parts.scheme.lower(), netloc, parts.path or "/", parts.query, parts.fragment))
    except (UnicodeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(("URL", "Введите", "Поддерживаются", "В URL", "Укажите", "Некоррект")):
            raise
        raise ValueError("Некорректный URL: проверьте домен и порт.") from exc


def _entropy(text: str) -> float:
    """Энтропия Шеннона распределения символов, в битах."""
    if not text:
        return 0.0
    n = len(text)
    return -sum((count / n) * math.log2(count / n) for count in Counter(text).values())


def _longest_run(text: str, kind: str) -> int:
    pattern = r"\d+" if kind == "digit" else r"[A-Za-z]+"
    return max((len(x) for x in re.findall(pattern, text)), default=0)


def features_from_normalized(url: str) -> dict[str, float]:
    """Извлечь признаки в неизменном порядке, общем для обучения и прогноза."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    path, query = parts.path, parts.query
    lower = url.lower()
    labels = host.split(".")
    suffix = labels[-1]
    try:
        ipaddress.ip_address(host)
        is_ip = 1.0
    except ValueError:
        is_ip = 0.0
    output = {
        "url_length": float(len(url)),
        "host_length": float(len(host)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "fragment_length": float(len(parts.fragment)),
        "https": float(parts.scheme == "https"),
        "is_ip": is_ip,
        "explicit_port": float(parts.port is not None),
        "host_labels": float(len(labels)),
        "max_host_label_length": float(max(map(len, labels), default=0)),
        "mean_host_label_length": sum(map(len, labels)) / max(1, len(labels)),
        "suffix_length": float(len(suffix)),
        "punycode": float("xn--" in host),
        "host_digit_ratio": sum(c.isdigit() for c in host) / max(1, len(host)),
        "host_hyphen_ratio": host.count("-") / max(1, len(host)),
        "url_digit_ratio": sum(c.isdigit() for c in url) / max(1, len(url)),
        "url_letter_ratio": sum(c.isalpha() for c in url) / max(1, len(url)),
        "url_upper_ratio": sum(c.isupper() for c in url) / max(1, len(url)),
        "url_nonascii_ratio": sum(ord(c) > 127 for c in url) / max(1, len(url)),
        "host_entropy": _entropy(host),
        "path_entropy": _entropy(path),
        "query_entropy": _entropy(query),
        "url_entropy": _entropy(url),
        "path_depth": float(sum(bool(x) for x in path.split("/"))),
        "query_parameters": float(query.count("&") + 1 if query else 0),
        "has_fragment": float(bool(parts.fragment)),
        "has_query": float(bool(query)),
        "double_slash_path": float("//" in path),
        "embedded_http": float("http" in (path + query).lower()),
        "encoded_characters": float(len(re.findall(r"%[0-9a-fA-F]{2}", url))),
        "longest_digit_run": float(_longest_run(url, "digit")),
        "longest_alpha_run": float(_longest_run(host, "alpha")),
        "host_vowel_ratio": sum(c in "aeiou" for c in host) / max(1, len(host)),
        "host_unique_ratio": len(set(host)) / max(1, len(host)),
        "host_suspicious_words": float(sum(word in host for word in SUSPICIOUS_WORDS)),
        "path_suspicious_words": float(sum(word in (path + query).lower() for word in SUSPICIOUS_WORDS)),
        "extension_html": float(path.lower().endswith((".htm", ".html"))),
        "extension_script": float(path.lower().endswith((".php", ".asp", ".aspx", ".jsp"))),
        "extension_archive": float(path.lower().endswith((".zip", ".exe", ".rar", ".apk"))),
        "www_prefix": float(host.startswith("www.")),
    }
    for symbol, name in [(".", "dot"), ("-", "hyphen"), ("_", "underscore"), ("/", "slash"), ("?", "question"), ("=", "equals"), ("&", "ampersand"), ("%", "percent"), ("@", "at"), ("~", "tilde"), (";", "semicolon"), (":", "colon")]:
        output[f"count_{name}"] = float(url.count(symbol))
    for suffix_value in ("com", "org", "net", "edu", "gov", "ru", "cn", "uk", "de", "xyz", "top", "online"):
        output[f"suffix_{suffix_value}"] = float(suffix == suffix_value)
    return output


FEATURE_NAMES = tuple(features_from_normalized("https://example.com/").keys())


def extract_features(url: str) -> tuple[str, dict[str, float]]:
    normalized = normalize_url(url)
    return normalized, features_from_normalized(normalized)


def canonical_domain_url(normalized_url: str) -> str:
    """Представление узла без www, пути, запроса, схемы и порта исходного URL."""
    host = urlsplit(normalized_url).hostname or ""
    if host.startswith("www."):
        host = host[4:]
    if ":" in host:
        host = "[" + host + "]"
    return "https://" + host + "/"


def domain_features(normalized_url: str) -> tuple[str, dict[str, float]]:
    """Признаки одной канонической формы; новые сетевые сведения не добавляются."""
    canonical = canonical_domain_url(normalized_url)
    return canonical, features_from_normalized(canonical)


def vectorize(features: dict[str, float]) -> np.ndarray:
    return np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float32)

