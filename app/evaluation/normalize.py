"""When two spellings mean the same.

Only differences without any meaning are ignored, such as case and white space. There is
no similarity score: "Vice President" never equals "President". Every other wording that
should be accepted has to be approved as an alias in the gold dataset.
"""

import re
import unicodedata
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

_TYPOGRAPHY = str.maketrans("‘’“”‐‑–—", "''\"\"----")
_TRACKING_PARAMETERS = re.compile(r"utm_\w+|(g|fb|y)clid|msclkid|ref")


def text_key(text: str) -> str:
    """Ignore case, white space, outer punctuation, and the style of quotes and dashes."""
    text = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY).casefold()
    return " ".join(text.split()).strip(" .,;:")


def email_key(address: str) -> str:
    return address.strip().casefold()


def url_key(url: str) -> str:
    """Return a key shared by all addresses of a page.

    ``http`` and ``https``, a leading ``www.``, a final slash, fragments and tracking
    parameters make no difference. The path does, including its case.
    """
    parts = urlsplit(url.strip())
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/")
    query = urlencode(
        sorted(
            (name, value)
            for name, value in parse_qsl(parts.query, keep_blank_values=True)
            if not _TRACKING_PARAMETERS.fullmatch(name.lower())
        )
    )
    return _host(url) + path + (f"?{query}" if query else "")


def profile_key(url: str) -> str:
    """Return a key for a personal LinkedIn profile.

    Country sites such as ``in.linkedin.com`` show the same profile, and so do longer
    addresses such as ``/in/name/en``.
    """
    host = _host(url)
    parts = [part for part in unquote(urlsplit(url.strip()).path).casefold().split("/") if part]
    if (host == "linkedin.com" or host.endswith(".linkedin.com")) and parts[:1] == ["in"]:
        return "linkedin.com/" + "/".join(parts[:2])
    return url_key(url)


def is_on_site(url: str, domain: str) -> bool:
    """Tell whether a web address belongs to a domain or one of its subdomains."""
    host = _host(url)
    is_web = urlsplit(url.strip()).scheme in ("http", "https")
    return is_web and (host == domain or host.endswith(f".{domain}"))


def _host(url: str) -> str:
    return (urlsplit(url.strip()).hostname or "").removeprefix("www.")
