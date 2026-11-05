"""Ranged subset fetch of training datapoints for storage-limited dev machines.

Opens a training archive remotely — stdlib :mod:`zipfile` over an
:class:`~dataprep.httprange.HttpRangeFile` — and extracts only the first ``limit``
datapoints instead of the full multi-GB zip; member CRCs are verified by
``zipfile`` on read. A subset writes **no** fetch marker, so a later full
``data-fetch`` still downloads and verifies the whole archive against the manifest.
"""

from __future__ import annotations

import fnmatch
import logging
import zipfile
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

import httpx

from dataprep import darus, paths
from dataprep.httprange import HttpRangeFile, RangeNotSupportedError, make_client
from dataprep.manifest import Manifest, ManifestFile

log = logging.getLogger(__name__)

DATAPOINT_PATTERN = "Sim_*.npz"


def select_members(names: Iterable[str], limit: int) -> list[str]:
    """Select the first ``limit`` datapoint members, in numeric ``Sim_<i>`` order.

    Parameters
    ----------
    names
        Archive member names; non-``Sim_*.npz`` members are ignored.
    limit
        Number of datapoints to select; must be positive.

    Returns
    -------
    list[str]
        At most ``limit`` member names.

    Raises
    ------
    ValueError
        If ``limit`` is not positive, there are no datapoint members, or a datapoint
        name has no integer index.
    """
    if limit <= 0:
        raise ValueError(f"subset limit must be positive, got {limit}")

    datapoints = [name for name in names if fnmatch.fnmatch(Path(name).name, DATAPOINT_PATTERN)]
    if not datapoints:
        raise ValueError(f"archive contains no {DATAPOINT_PATTERN} members")

    # Numeric order: string sorting would pick Sim_1, Sim_10, Sim_100, ...
    def index_of(name: str) -> int:
        try:
            return int(Path(name).stem.split("_")[1])
        except (IndexError, ValueError) as error:
            raise ValueError(f"unparseable datapoint name: {name}") from error

    return sorted(datapoints, key=index_of)[:limit]


def fetch_subset(
    manifest: Manifest,
    entry: ManifestFile,
    raw_dir: Path,
    limit: int,
    *,
    client: httpx.Client | None = None,
) -> None:
    """Extract ``limit`` datapoints of ``entry`` into its raw directory via ranged reads.

    Raises
    ------
    RuntimeError
        If the server does not serve HTTP range requests.
    """
    url = darus.access_url(manifest.dataverse_url, entry.file_id)
    target_dir = raw_dir / entry.directory if entry.directory else raw_dir
    paths.ensure_dir(target_dir)

    try:
        with ExitStack() as stack:
            if client is None:
                client = stack.enter_context(make_client())
            remote = HttpRangeFile(url, entry.size, client)  # size from the manifest pin
            with zipfile.ZipFile(remote) as archive:
                members = select_members(archive.namelist(), limit)
                log.info("%s: extracting %d of the archive's datapoints", entry.name, len(members))
                for member in members:
                    archive.extract(member, target_dir)
    except RangeNotSupportedError as error:
        raise RuntimeError(
            f"{manifest.dataverse_url} does not serve HTTP range requests; "
            "run the full `data-fetch` on a machine with enough storage instead"
        ) from error
