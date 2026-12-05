"""Coordinate experiment access to the local Hugging Face model cache."""

import re
from contextlib import contextmanager
from pathlib import Path

from .config import MODEL_IDS


def model_cache_path(model):
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(model.get("cache_dir") or HF_HUB_CACHE).resolve()


@contextmanager
def model_cache_lock(cache, *, exclusive=False):
    """Let runs share a cache unless one is rotating its checkpoints."""
    try:
        import fcntl
    except ImportError:
        if exclusive:
            raise RuntimeError("Automatic cache rotation requires POSIX file locking")
        yield
        return

    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".ego_context.lock").open("a") as handle:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another experiment is using the model cache at {cache}") from error
        yield


def pinned_snapshot(model):
    revision = model.get("revision") or ""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Cache rotation requires a pinned revision for {model['name']}")
    return MODEL_IDS[model["name"]], revision


def cached_snapshots(cache):
    from huggingface_hub import scan_cache_dir

    return {
        (repo.repo_id, item.commit_hash): repo
        for repo in scan_cache_dir(cache).repos
        if repo.repo_type == "model"
        for item in repo.revisions
    }


def evict_snapshot(cache, snapshot):
    from huggingface_hub import scan_cache_dir

    model_id, revision = snapshot
    info = scan_cache_dir(cache)
    repo = next(
        (
            repo for repo in info.repos
            if repo.repo_type == "model" and repo.repo_id == model_id
            and any(item.commit_hash == revision for item in repo.revisions)
        ),
        None,
    )
    if repo is None:
        return 0
    plan = info.delete_revisions(revision)
    paths = plan.repos | plan.snapshots | plan.blobs | plan.refs
    root = repo.repo_path.resolve()
    if not root.is_relative_to(cache) or any(
        not path.resolve().is_relative_to(root) for path in paths
    ):
        raise RuntimeError(f"Cache deletion for {model_id} would affect another repository")
    plan.execute()
    return plan.expected_freed_size
