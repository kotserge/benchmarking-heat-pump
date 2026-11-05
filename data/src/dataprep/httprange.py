"""A seekable read-only file over HTTP Range requests.

The shim that lets stdlib :mod:`zipfile` open a remote archive without downloading
it: ``zipfile`` does all the format work (end-of-central-directory, zip64, member
CRC verification on read) against this file-like, which fetches at least
:data:`MIN_FETCH` bytes per request and serves subsequent reads from the cached
block — so ``zipfile``'s many small reads don't each hit the network.
"""

from __future__ import annotations

import io

import httpx

# Minimum bytes per Range request; smaller reads are served from the cached block
MIN_FETCH = 1 << 20

DEFAULT_TIMEOUT_S = 60.0

# HTTP status of a successful Range response.
HTTP_PARTIAL_CONTENT = 206


class RangeNotSupportedError(RuntimeError):
    """Raised when the server answers a Range request with a full response (200, not 206)."""


def make_client() -> httpx.Client:
    """Create the download layer's default HTTP client (redirect-following, finite timeout)."""
    return httpx.Client(follow_redirects=True, timeout=DEFAULT_TIMEOUT_S)


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file backed by HTTP Range requests.

    Parameters
    ----------
    url
        Resource URL; the server must answer Range requests with HTTP 206.
    size
        The resource's exact byte length (taken from the manifest, no HEAD request);
        must be positive.
    client
        HTTP client; the caller owns it and its lifetime.

    Raises
    ------
    ValueError
        If ``size`` is not positive.
    """

    def __init__(self, url: str, size: int, client: httpx.Client) -> None:
        super().__init__()
        if size <= 0:
            raise ValueError(f"resource size must be positive, got {size}")
        self._url = url
        self._size = size
        self._client = client
        self._pos = 0

        # The most recently fetched block; reads inside it never hit the network.
        self._block_start = 0
        self._block = b""

    def readable(self) -> bool:
        """Return ``True``."""
        return True

    def seekable(self) -> bool:
        """Return ``True``."""
        return True

    def tell(self) -> int:
        """Return the current position."""
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move to ``offset`` relative to ``whence`` and return the new position.

        Raises ``ValueError`` on an unknown ``whence`` or a negative resulting position.
        """
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._pos + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if position < 0:
            raise ValueError(f"negative seek position: {position}")
        self._pos = position
        return self._pos

    def read(self, size: int = -1) -> bytes:
        """Read up to ``size`` bytes (all remaining when negative) from the position.

        Raises
        ------
        RangeNotSupportedError
            If the server ignores the Range header.
        RuntimeError
            If a range response is empty.
        """
        remaining = max(self._size - self._pos, 0)
        length = remaining if size < 0 else min(size, remaining)
        if length == 0:
            return b""

        # Assemble from cached blocks, fetching (at least MIN_FETCH) on every miss.
        out = bytearray()
        while len(out) < length:
            if not self._cached(self._pos):
                self._fetch(self._pos, max(length - len(out), MIN_FETCH))
            offset = self._pos - self._block_start
            take = min(length - len(out), len(self._block) - offset)
            if take <= 0:  # an empty 206 body would otherwise loop forever
                raise RuntimeError(f"{self._url}: empty range response at offset {self._pos}")
            out += self._block[offset : offset + take]
            self._pos += take
        return bytes(out)

    def _cached(self, position: int) -> bool:
        return self._block_start <= position < self._block_start + len(self._block)

    def _fetch(self, start: int, length: int) -> None:
        end = min(start + length, self._size) - 1
        response = self._client.get(self._url, headers={"Range": f"bytes={start}-{end}"})
        response.raise_for_status()
        if response.status_code != HTTP_PARTIAL_CONTENT:
            raise RangeNotSupportedError(
                f"{self._url}: server ignored the Range request (HTTP {response.status_code})"
            )
        self._block_start = start
        self._block = response.content
