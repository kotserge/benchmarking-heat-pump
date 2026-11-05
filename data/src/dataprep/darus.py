"""The DaRUS (Dataverse) network seam.

All network access of the pipeline goes through this module and
:mod:`dataprep.httprange`, both on plain ``httpx``: one version-pinned file-listing
GET against the Dataverse REST API, plus streaming and ranged byte transfers. Tests
fake the network via ``httpx.MockTransport``.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import httpx

from dataprep.httprange import make_client
from dataprep.manifest import Manifest, ManifestFile


def files_from_listing(
    listing: list[dict[str, Any]], *, doi: str, dataverse_url: str, version: str
) -> Manifest:
    """Build a :class:`Manifest` from a Dataverse version-files listing.

    Parameters
    ----------
    listing
        The ``data`` array of a ``/versions/<version>/files`` response.
    doi, dataverse_url, version
        Dataset identity recorded in the manifest.

    Returns
    -------
    Manifest
        One entry per listed file, in listing order.

    Raises
    ------
    ValueError
        If a file's checksum type is not MD5.
    """
    entries: list[ManifestFile] = []
    for item in listing:
        datafile = item["dataFile"]

        # Verification only implements MD5; any other checksum type is rejected.
        checksum = datafile["checksum"]
        if checksum["type"] != "MD5":
            raise ValueError(
                f"{datafile['filename']}: unsupported checksum type {checksum['type']!r}"
            )

        entries.append(
            ManifestFile(
                name=str(datafile["filename"]),
                directory=str(item.get("directoryLabel", "")),
                file_id=int(datafile["id"]),
                size=int(datafile["filesize"]),
                md5=str(checksum["value"]),
            )
        )

    return Manifest(doi=doi, dataverse_url=dataverse_url, version=version, files=tuple(entries))


def fetch_manifest(
    dataverse_url: str, doi: str, version: str, *, client: httpx.Client | None = None
) -> Manifest:
    """Fetch the file listing of one dataset version from the live instance.

    Parameters
    ----------
    dataverse_url
        Base URL of the Dataverse instance.
    doi
        Persistent identifier, e.g. ``"doi:10.18419/DARUS-5806"``.
    version
        Dataset version to list, e.g. ``"4.0"``.
    client
        HTTP client to use; a default client from :func:`make_client` when ``None``.

    Returns
    -------
    Manifest
        The listing as a manifest.

    Raises
    ------
    httpx.HTTPStatusError
        If the request fails.
    ValueError
        If Dataverse does not answer ``OK``, the listing is empty, or a checksum is
        not MD5.
    """
    url = f"{dataverse_url}/api/v1/datasets/:persistentId/versions/{version}/files"

    with ExitStack() as stack:
        if client is None:
            client = stack.enter_context(make_client())
        response = client.get(url, params={"persistentId": doi})
    response.raise_for_status()

    payload = response.json()
    if payload.get("status") != "OK":
        raise ValueError(f"{doi} version {version}: Dataverse answered {payload.get('status')!r}")
    listing = payload["data"]
    if not listing:
        raise ValueError(f"{doi} version {version}: empty file listing")

    return files_from_listing(listing, doi=doi, dataverse_url=dataverse_url, version=version)


def access_url(dataverse_url: str, file_id: int) -> str:
    """Return the direct data-access URL of one DaRUS file id."""
    return f"{dataverse_url}/api/access/datafile/{file_id}"
