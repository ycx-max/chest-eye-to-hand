"""Central result directories with a compatible per-session entry."""
import os
from pathlib import Path


def centralize_results(session, root):
    """Move an idle session's results once; never merge/overwrite another run."""
    root = Path(root).resolve()
    session = Path(session).absolute()
    legacy = session / "results"
    # Custom scratch/TCP roots retain their isolated output layout.
    if root.name != "sessions":
        return legacy
    if not session.is_relative_to(root) or session.resolve() != session:
        raise ValueError("会话路径无效")
    target = root.parent / "results" / session.name
    if target.resolve() != target:
        raise ValueError("集中结果路径无效")
    if legacy.is_symlink():
        if legacy.resolve() != target or not target.is_dir():
            raise ValueError("已有结果链接不匹配")
        return target
    if target.exists():
        raise FileExistsError("集中结果目录已存在，拒绝覆盖：" + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    moved = legacy.exists()
    if moved:
        if not legacy.is_dir():
            raise ValueError("原结果路径不是目录")
        legacy.rename(target)
    else:
        target.mkdir()
    try:
        legacy.symlink_to(os.path.relpath(target, session), target_is_directory=True)
    except OSError:
        if moved:
            target.rename(legacy)
        else:
            target.rmdir()
        raise
    return target
