"""Deciding whether an email address on a company's website is the company's own contact.

An address at the company's domain is. An address elsewhere can be genuine, such as that of
a press agency, but it can also belong to a customer, or be named in a warning about fake
senders. It therefore needs an official contact page that offers it. A domain that looks like
the company's is the most deceptive one, so the page also has to link to it.
"""

import re
from collections.abc import Iterable
from urllib.parse import urlsplit

from app.schemas import ContactDomain, EmailMention
from app.urls import is_in_scope, registered_domain

MIN_BRAND_LENGTH = 4  # Shorter names are part of many others.

# The page itself, not one below it: a joint press release names the partner's contact too.
_OFFICIAL_PAGE = re.compile(
    r"^(?!.*/(blog|news|articles?|stories|customers?|events?|docs?)/).*/([\w-]+-)?"
    r"(contacts?(-(us|sales|support|info))?|(press|media)(-(contacts?|media|kit|room|inquiries))?"
    r"|newsroom|support|get-in-touch|imprint|impressum|legal-notice)(\.\w+)?/?$"
)
_INVITATION = re.compile(
    r"\b(contacts?|e-?mail|write|reach|press|media|inquir(y|ies)|enquir(y|ies)|support|sales"
    r"|questions?|get in touch|representative|agency)\b",
    re.IGNORECASE,
)
# The address of a cheat, of an authority, or of somebody else who is mentioned.
_NOT_OURS = re.compile(
    r"\b(phish\w*|scam\w*|fraud\w*|fake\w*|impersonat\w*|spoof\w*|suspicious|beware|warning"
    r"|legitimate|not (affiliated|associated|from us)|never|do(es)? not|don['’]t|report\w*"
    r"|customers?|clients?|partners?|authorit(y|ies)|commission\w*|regulators?|ombuds\w*"
    r"|example|for instance)\b",
    re.IGNORECASE,
)


def is_own_address(email: str, domain: str) -> bool:
    """Tell whether an address is at the company's domain or one of its subdomains.

    ``domain`` is the website's. It can be a subdomain itself, such as about.acme.com.
    """
    host = email.rpartition("@")[2].lower()
    return is_in_scope(f"https://{host}/", registered_domain(domain))


def is_similar_domain(email: str, domain: str) -> bool:
    """Recognise other domains with the company's name, such as acme.io or acme-login.com."""
    host = email.rpartition("@")[2].lower()
    ours, theirs = (_letters(registered_domain(name).split(".")[0]) for name in (domain, host))
    return ours == theirs or (len(ours) >= MIN_BRAND_LENGTH and ours in _letters(host))


def judge_address(mentions: Iterable[EmailMention], domain: str) -> ContactDomain | None:
    """Tell what kind of contact an address is, or ``None`` if it may not be the company's.

    ``mentions`` are all places on the company's website that name this address.
    """
    mentions = list(mentions)
    if not mentions:
        return None
    email = mentions[0].email
    if is_own_address(email, domain):
        return ContactDomain.COMPANY
    # One warning about an address counts more than anything else that names it.
    if any(_NOT_OURS.search(_around(mention)) for mention in mentions):
        return None
    offered = [mention for mention in mentions if _is_offered(mention, domain)]
    if is_similar_domain(email, domain):
        is_linked = any(mention.is_domain_linked for mention in offered)
        return ContactDomain.SIMILAR if is_linked else None
    return ContactDomain.THIRD_PARTY if offered else None


def _is_offered(mention: EmailMention, domain: str) -> bool:
    """Tell whether an official page of the company names the address as a contact."""
    url = str(mention.source_url)
    path = urlsplit(url).path.lower()
    return (
        is_in_scope(url, domain)
        and _OFFICIAL_PAGE.search(path) is not None
        and _INVITATION.search(_around(mention)) is not None
    )


def _around(mention: EmailMention) -> str:
    """Return the text around the address, without the address's own words."""
    return mention.context.lower().replace(mention.email, " ")


def _letters(name: str) -> str:
    return re.sub(r"[\W_]", "", name)
