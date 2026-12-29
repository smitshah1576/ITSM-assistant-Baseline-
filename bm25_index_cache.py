import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


CACHE_FORMAT_VERSION = 1


def load_index_cache(
    path: Path,
    *,
    kind: str,
    index_version: int,
    rebuild_command: str,
) -> Any:
    try:
        with path.open("rb") as cache_file:
            cache = pickle.load(cache_file)
    except (
        pickle.UnpicklingError,
        EOFError,
        AttributeError,
        ImportError,
        IndexError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"The {kind} BM25 cache is unreadable. "
            f"Rebuild it with: {rebuild_command}"
        ) from exc

    if (
        not isinstance(cache, dict)
        or cache.get("format_version") != CACHE_FORMAT_VERSION
        or cache.get("kind") != kind
        or cache.get("index_version") != index_version
        or "payload" not in cache
    ):
        raise ValueError(
            f"The {kind} BM25 cache is invalid or outdated. "
            f"Rebuild it with: {rebuild_command}"
        )

    return cache["payload"]


def save_index_cache(
    path: Path,
    payload: Any,
    *,
    kind: str,
    index_version: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {
        "format_version": CACHE_FORMAT_VERSION,
        "kind": kind,
        "index_version": index_version,
        "payload": payload,
    }

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as cache_file:
            temporary_path = Path(cache_file.name)
            pickle.dump(cache, cache_file, protocol=pickle.HIGHEST_PROTOCOL)

        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
