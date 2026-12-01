"""Layer 4: Sandboxed File Operations Tools for CDM-1.
Guarantees sandbox path jail enforcement, preventing path traversal attacks.
"""

from typing import Dict, Any, Optional, List
import hashlib
import os
import re
from pathlib import Path
from cdm.execution.tools.base import BaseTool


def get_default_sandbox_root() -> str:
    """Returns configured sandbox root under CDM_DATA_DIR; never defaults to cwd."""
    env_root = os.environ.get("CDM_SANDBOX_ROOT")
    if env_root:
        return env_root
    data_dir = os.environ.get("CDM_DATA_DIR", "experiments")
    return os.path.join(data_dir, "sandboxes")


def sanitize_tenant_id(tenant_id: str) -> str:
    """Sanitizes a tenant_id into a safe single directory name."""
    raw = (tenant_id or "").strip()
    if not raw:
        return "default_tenant"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw).strip("._")
    # Distinct tenants must never share a directory: disambiguate whenever sanitizing lost information
    # (or the filesystem would, by folding case).
    lossy = cleaned != raw or (os.name == "nt" and cleaned != cleaned.lower())
    if lossy:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{cleaned or 'tenant'}-{digest}"
    return cleaned


def reject_git_metadata_path(path: str) -> None:
    """Blocks writes into .git: planted hooks, filters or config would execute on the host via the git tools."""
    for part in str(path).replace("\\", "/").split("/"):
        base = part.split(":")[0].rstrip(" .").lower()
        if base in (".git", "git~1"):
            raise PermissionError(f"Access denied: writing to git metadata path '{path}' is prohibited.")


def get_tenant_sandbox_dir(sandbox_root: str, tenant_id: str) -> str:
    """Returns and ensures <sandbox_root>/<sanitized_tenant_id>/ with 0700 permissions."""
    root_canon = os.path.realpath(sandbox_root)
    os.makedirs(root_canon, mode=0o700, exist_ok=True)
    tenant_dir = os.path.join(root_canon, sanitize_tenant_id(tenant_id))
    os.makedirs(tenant_dir, mode=0o700, exist_ok=True)
    try:
        os.chmod(tenant_dir, 0o700)
    except OSError:
        pass
    return tenant_dir


def validate_sandbox_root(
    sandbox_root: str,
    app_dir: Optional[str] = None,
    forbidden_files: Optional[List[str]] = None,
) -> None:
    """Refuses to start if sandbox_root is root ('/'), a direct child of root, or overlaps app/key/DB files."""
    if not sandbox_root or str(sandbox_root).strip() == "/":
        raise RuntimeError("CRITICAL SECURITY FAILURE: CDM_SANDBOX_ROOT cannot be '/'.")
    sandbox_canon = os.path.realpath(sandbox_root)
    p = Path(sandbox_canon)
    if p == p.parent or p.parent == p.parent.parent:
        raise RuntimeError(
            f"CRITICAL SECURITY FAILURE: CDM_SANDBOX_ROOT '{sandbox_canon}' cannot be root or a direct child of root."
        )
    if app_dir:
        app_canon = os.path.realpath(app_dir)
        if sandbox_canon == app_canon or app_canon.startswith(sandbox_canon + os.sep):
            raise RuntimeError(
                f"CRITICAL SECURITY FAILURE: CDM_SANDBOX_ROOT '{sandbox_canon}' overlaps application directory '{app_canon}'."
            )
        for sub in ("api", "cdm", "scripts", "tests"):
            sub_canon = os.path.join(app_canon, sub)
            if sandbox_canon == sub_canon or sandbox_canon.startswith(sub_canon + os.sep):
                raise RuntimeError(
                    f"CRITICAL SECURITY FAILURE: CDM_SANDBOX_ROOT '{sandbox_canon}' overlaps application directory '{sub_canon}'."
                )

    for fpath in forbidden_files or []:
        if not fpath:
            continue
        f_canon = os.path.realpath(fpath)
        if (
            f_canon == sandbox_canon
            or f_canon.startswith(sandbox_canon + os.sep)
            or sandbox_canon.startswith(f_canon + os.sep)
        ):
            raise RuntimeError(
                f"CRITICAL SECURITY FAILURE: CDM_SANDBOX_ROOT '{sandbox_canon}' overlaps sensitive file '{f_canon}'."
            )


def _resolve_sandbox_path(
    rel_or_abs_path: str,
    sandbox_root: str,
    tenant_id: Optional[str] = None,
) -> str:
    """Resolves path and verifies it strictly resides within the sandboxed (optionally per-tenant) directory."""
    if rel_or_abs_path is None or not isinstance(rel_or_abs_path, str):
        raise ValueError("Path must be a string.")
    rel_or_abs_path = rel_or_abs_path or "."
    norm = rel_or_abs_path.replace("\\", "/")
    if norm == ".." or norm.startswith("../") or "/../" in norm or norm.endswith("/.."):
        raise PermissionError(f"Access denied: path '{rel_or_abs_path}' escapes sandbox root '{sandbox_root}' (path traversal '..').")

    if tenant_id:
        root_canon = os.path.realpath(get_tenant_sandbox_dir(sandbox_root, tenant_id))
    else:
        root_canon = os.path.realpath(sandbox_root)

    if os.path.isabs(rel_or_abs_path):
        full_path = os.path.realpath(rel_or_abs_path)
    else:
        full_path = os.path.realpath(os.path.join(root_canon, rel_or_abs_path))

    if not (full_path == root_canon or full_path.startswith(root_canon + os.sep)):
        raise PermissionError(f"Access denied: path '{rel_or_abs_path}' escapes sandbox root '{root_canon}'.")
    return full_path


class FileReadTool(BaseTool):
    """Sandboxed file reading tool."""

    def __init__(self, sandbox_root: Optional[str] = None, isolate_tenants: bool = False):
        super().__init__(name="read_file", description="Reads text contents of a file within sandbox.")
        self.sandbox_root = sandbox_root or get_default_sandbox_root()
        self.isolate_tenants = isolate_tenants

    def validate_args(self, args: Dict[str, Any]) -> Optional[str]:
        base_err = super().validate_args(args)
        if base_err:
            return base_err
        if not args.get("path") or not isinstance(args.get("path"), str):
            return "Parameter 'path' is required and must be a non-empty string."
        return None

    def _run(self, args: Dict[str, Any], tenant_id: str) -> Dict[str, Any]:
        path = args.get("path")
        if not path:
            raise ValueError("Parameter 'path' is required.")
        target = _resolve_sandbox_path(path, self.sandbox_root, tenant_id=tenant_id if self.isolate_tenants else None)
        if not os.path.isfile(target):
            raise FileNotFoundError(f"File not found: {path}")

        with open(target, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(65536) # Max 64KB
        return {"path": path, "content": content, "size_bytes": os.path.getsize(target)}


class FileWriteTool(BaseTool):
    """Sandboxed file writing tool."""

    def __init__(self, sandbox_root: Optional[str] = None, isolate_tenants: bool = False):
        super().__init__(name="write_file", description="Writes text content to a file within sandbox.")
        self.sandbox_root = sandbox_root or get_default_sandbox_root()
        self.isolate_tenants = isolate_tenants

    def validate_args(self, args: Dict[str, Any]) -> Optional[str]:
        base_err = super().validate_args(args)
        if base_err:
            return base_err
        if not args.get("path") or not isinstance(args.get("path"), str):
            return "Parameter 'path' is required and must be a non-empty string."
        return None

    def _run(self, args: Dict[str, Any], tenant_id: str) -> Dict[str, Any]:
        path = args.get("path")
        content = args.get("content", "")
        if not path:
            raise ValueError("Parameter 'path' is required.")
        reject_git_metadata_path(path)
        target = _resolve_sandbox_path(path, self.sandbox_root, tenant_id=tenant_id if self.isolate_tenants else None)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(content)
        return {"path": path, "bytes_written": len(content.encode("utf-8")), "success": True}


class FileEditTool(BaseTool):
    """Sandboxed file search-and-replace tool."""

    def __init__(self, sandbox_root: Optional[str] = None, isolate_tenants: bool = False):
        super().__init__(name="edit_file", description="Replaces occurrences of text in a file within sandbox.")
        self.sandbox_root = sandbox_root or get_default_sandbox_root()
        self.isolate_tenants = isolate_tenants

    def validate_args(self, args: Dict[str, Any]) -> Optional[str]:
        base_err = super().validate_args(args)
        if base_err:
            return base_err
        if not args.get("path") or not isinstance(args.get("path"), str):
            return "Parameter 'path' is required and must be a non-empty string."
        if args.get("find") is None or args.get("replace") is None:
            return "Parameters 'find' and 'replace' are required."
        return None

    def _run(self, args: Dict[str, Any], tenant_id: str) -> Dict[str, Any]:
        path = args.get("path")
        old_str = args.get("find")
        new_str = args.get("replace")
        if not path or old_str is None or new_str is None:
            raise ValueError("Parameters 'path', 'find', and 'replace' are required.")
        reject_git_metadata_path(path)
        target = _resolve_sandbox_path(path, self.sandbox_root, tenant_id=tenant_id if self.isolate_tenants else None)
        if not os.path.isfile(target):
            raise FileNotFoundError(f"File not found: {path}")

        with open(target, "r", encoding="utf-8") as f:
            orig = f.read()

        if old_str not in orig:
            raise ValueError(f"Target string not found in {path}")

        updated = orig.replace(old_str, new_str)
        with open(target, "w", encoding="utf-8") as f:
            f.write(updated)
        return {"path": path, "replacements": orig.count(old_str), "success": True}
