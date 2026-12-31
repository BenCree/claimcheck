"""The web address that all of claimcheck's own terms start with.

The published files name every term by a web address. Most terms come from a standard. Some things have no place in it,
such as a verdict, or in Croissant the unit of a column. For those claimcheck has its own terms, and every module that
writes one takes the address from here.

An address like this is a name, and it may exist without a page behind it. That is how it is at the moment:

    curl --head https://w3id.org/claimcheck/     # DOES NOT DEREFERENCE: there is no page yet

w3id.org is a free service that forwards such addresses to a page. To get one, ask for `claimcheck` with a pull
request at https://github.com/perma-id/w3id.org, and set `RESOLVES` to True here.
"""

from __future__ import annotations

import re
from urllib.parse import quote

__all__ = ["BASE", "NS", "RESOLVES", "escaped", "licence_address", "of_project"]

#: The start of every address that claimcheck makes, also those of a project, its files and its claims.
BASE = "https://w3id.org/claimcheck/"

#: The start of the terms themselves, such as `unit`, `verdict` and `origin`.
NS = BASE + "ns#"

#: Whether there is a page behind the addresses. Once this is True, `tests/test_namespace.py` asks for the page. The
#: tests refuse the network, so let that one request through in `tests/conftest.py`.
RESOLVES = False


def of_project(name: str) -> str:
    """The start of every address that belongs to one project alone, such as those of its files and claims.

    Without it, two projects that both have a `data/x.csv` would use one address for two files, and a store that holds
    both would mix them up without an error.

    Examples
    --------
    >>> of_project("my project")
    'https://w3id.org/claimcheck/exp/my%20project/'
    """
    return f"{BASE}exp/{quote(str(name), safe='')}/"


def escaped(name: str) -> str:
    """The name with a code in place of every character that no address may have, such as `%20` for a space.

    Everything else stays as it is, so a name that is fine keeps its address.

    Examples
    --------
    >>> escaped("data/my table.csv")
    'data/my%20table.csv'
    """
    return re.sub(r'[\s<>"{}|\\^`]', lambda character: quote(character[0]), str(name))


def licence_address(licence: str) -> str | None:
    """The web address of a licence, or None if it is neither an address nor a short name from the list of SPDX.

    That list (https://spdx.org/licenses/) has a page for each licence. Nothing here looks a name up, so only `MIT` and
    names with a version, as in `CC-BY-4.0`, count as one. For `proprietary` or `LICENSE.txt` there is no such page.

    Examples
    --------
    >>> licence_address("CC-BY-4.0")
    'https://spdx.org/licenses/CC-BY-4.0'
    """
    if re.fullmatch(r"MIT|[A-Za-z0-9.+-]+-\d[A-Za-z0-9.+-]*", licence):
        return f"https://spdx.org/licenses/{licence}"
    return licence if "://" in licence and escaped(licence) == licence else None
