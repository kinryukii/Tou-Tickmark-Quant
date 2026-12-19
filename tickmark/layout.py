"""Physical project roots and bounded path resolution for the development entry points."""
import os
import stat
from dataclasses import dataclass, fields
from pathlib import Path


MARKET_DATA_LOCATIONS = {
    "etf_daily": (("美股日线", "ETF"), ("T1补充", "美股ETF日线")),
    "etf_actions": (("美股日线", "ETF企业行动"), ("T1补充", "美股ETF企业行动")),
    "member_minutes": (("美股分钟线", "成员补充"), ("T1补充", "美股成员分钟线")),
    "tech_etf_daily": (("美股日线", "ETF", "tiingo-tech-subsector-eod-v1"),
                       ("T2", "daily", "tiingo-tech-subsector-eod-v1")),
}


def _plain(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Linked or redirected project path: {path}")


def safe_child(root, *parts):
    """Check existing components, including dangling links, without listing directory contents."""
    base = Path(os.path.abspath(root))
    for parent in reversed(base.parents):
        _plain(parent)
    _plain(base)
    result = base
    for item in parts:
        fragment = Path(item)
        if not fragment.parts or fragment.anchor or ".." in fragment.parts:
            raise ValueError(f"Expected a relative path below {base}: {item}")
        for name in fragment.parts:
            if ":" in name or "\\" in name or name.endswith((".", " ")):
                raise ValueError(f"Invalid artifact path component: {name}")
            result = result / name
            _plain(result)
    return result


def market_data_directory(root, role):
    """Prefer the published shared collection; keep the original path for legacy roots."""
    shared_parts, original_parts = MARKET_DATA_LOCATIONS[role]
    shared = safe_child(root, *shared_parts)
    if shared.exists():
        if not shared.is_dir():
            raise ValueError(f"Expected a shared market data directory: {shared}")
        return shared
    return safe_child(root, *original_parts)


def check_tree(path):
    """Reject redirected entries in an existing artifact tree before recursive operations."""
    root = safe_child(path)
    if not root.is_dir():
        return
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                node = Path(entry.path)
                _plain(node)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(node)


@dataclass(frozen=True)
class Layout:
    source: Path
    data: Path
    training: Path
    results: Path
    analysis: Path
    formal: Path

    def __post_init__(self):
        roots = []
        for field in fields(self):
            value = Path(getattr(self, field.name))
            if not value.is_absolute():
                raise ValueError(f"Expected an absolute {field.name} root")
            value = safe_child(value)
            if value == value.parent or (value.exists() and not value.is_dir()):
                raise ValueError(f"Invalid {field.name} directory: {value}")
            object.__setattr__(self, field.name, value)
            roots.append(value)
        if len(set(roots)) != len(roots) or len({p.parent for p in roots}) != 1:
            raise ValueError("Source, data, training, results, analysis and formal test must be distinct sibling directories")

    @classmethod
    def from_config(cls, source, config):
        source = Path(os.path.abspath(source))
        def configured(key):
            route = Path(config[key])
            # Relative config names identify siblings, independent of a clone's drive letter.
            if not route.is_absolute() and (len(route.parts) != 2 or route.parts[0] != ".."):
                raise ValueError(f"{key} must identify a sibling directory")
            root = Path(os.path.abspath(source / route))
            suffix = "-" + key.removesuffix("_root").replace("_", "-").upper()
            if not root.name.upper().endswith(suffix):
                raise ValueError(f"Configured {key} must identify its {suffix} domain")
            return root
        return cls(source, configured("data_root"), configured("training_root"),
                   configured("results_root"), configured("analysis_root"), configured("formal_test_root"))

    def delivery_path(self, requested):
        """Authorize the data producer CLI before it enumerates or hashes any inputs."""
        path = Path(requested).absolute()
        if not path.is_relative_to(self.data):
            raise ValueError("A development delivery must be inside the configured data root")
        return safe_child(self.data, *path.relative_to(self.data).parts)

    def scope(self, role, name):
        if role not in ("training", "results", "analysis") or name not in ("engineering", "development"):
            raise ValueError(f"Invalid development output domain: {role}/{name}")
        return safe_child(getattr(self, role), name)

    def path(self, role, name, *parts):
        return safe_child(self.scope(role, name), *parts)
