"""Committed download manifests: the reproducibility contract of `data-fetch`.

A manifest pins one DaRUS dataset at one released version: its DOI, the Dataverse
instance, and every file with id, size, and MD5. Downloads verify against the manifest
(not against live metadata), so a file changed upstream raises on download.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ManifestFile:
    """One published file of a dataset version.

    Attributes
    ----------
    directory
        DaRUS directory label; ``""`` for root-level files.
    """

    name: str
    directory: str
    file_id: int
    size: int
    md5: str

    @property
    def path(self) -> Path:
        """Return the file's relative location as published (directory label + name)."""
        return Path(self.directory) / self.name if self.directory else Path(self.name)


@dataclass(frozen=True)
class Manifest:
    """A DaRUS dataset pinned at one released version.

    Attributes
    ----------
    doi
        Persistent identifier, e.g. ``"doi:10.18419/DARUS-5806"``.
    version
        Released version number, e.g. ``"3"``.
    """

    doi: str
    dataverse_url: str
    version: str
    files: tuple[ManifestFile, ...]

    def file_named(self, name: str) -> ManifestFile:
        """Return the entry called ``name``; raise ``KeyError`` if the manifest lacks it."""
        for entry in self.files:
            if entry.name == name:
                return entry
        raise KeyError(f"manifest {self.doi} has no file named {name!r}")

    def restricted(
        self, *, directory: str | None = None, files: Sequence[str] | None = None
    ) -> Manifest:
        """Return a copy keeping only ``directory`` and/or ``files``.

        Multi-problem datasets (e.g. PDEBench, one DOI with 336 files) pin only the
        step's own files this way.

        Parameters
        ----------
        directory
            Directory label; keeps entries in it or nested below it.
        files
            Exact file names to keep, in this order; every name must exist.

        Returns
        -------
        Manifest
            The restricted manifest.

        Raises
        ------
        KeyError
            If a name in ``files`` is not in the (directory-restricted) manifest.
        ValueError
            If the restriction matches no files.
        """
        selected = self.files

        # Directory restriction: the label itself or anything nested below it.
        if directory is not None:
            selected = tuple(
                entry
                for entry in selected
                if entry.directory == directory or entry.directory.startswith(f"{directory}/")
            )

        # Name restriction: exact matches only, and every requested name must exist.
        if files is not None:
            by_name = {entry.name: entry for entry in selected}
            missing = [name for name in files if name not in by_name]
            if missing:
                raise KeyError(f"manifest {self.doi} has no file(s) {missing!r}")
            selected = tuple(by_name[name] for name in files)

        # An empty manifest is rejected
        if not selected:
            raise ValueError(
                f"manifest {self.doi}: restriction matched no files (directory={directory!r})"
            )
        return Manifest(self.doi, self.dataverse_url, self.version, selected)


def write_manifest(manifest: Manifest, path: Path) -> None:
    """Serialize ``manifest`` to YAML at ``path`` (fixed key order, parents created)."""
    payload = {
        "doi": manifest.doi,
        "dataverse_url": manifest.dataverse_url,
        "version": manifest.version,
        "files": [asdict(entry) for entry in manifest.files],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def read_manifest(path: Path) -> Manifest:
    """Load a manifest written by :func:`write_manifest`."""
    raw = yaml.safe_load(path.read_text())
    return Manifest(
        doi=str(raw["doi"]),
        dataverse_url=str(raw["dataverse_url"]),
        version=str(raw["version"]),
        files=tuple(
            ManifestFile(
                name=str(entry["name"]),
                directory=str(entry["directory"]),
                file_id=int(entry["file_id"]),
                size=int(entry["size"]),
                md5=str(entry["md5"]),
            )
            for entry in raw["files"]
        ),
    )
