"""Layer 4: Real Container-Sandboxed Shell Execution Tool for CDM-1.
Executes non-interactive commands strictly inside an isolated Docker container:
- Zero host execution: strictly requires Docker; never falls back to host
- Disabled by default; requires explicit configuration
- --network none (no outbound or inbound networking)
- --read-only root filesystem
- Hard resource bounds (memory, cpu, pids-limit)
- Non-root execution user (1000:1000)
- Writable tmpfs /tmp or mounted workspace
- Hard timeout that forcibly kills the container
- Argument lists only (zero shell=True invocation)
"""

from typing import Dict, Any, Optional
import subprocess
import os
import uuid
from cdm.execution.tools.base import BaseTool


# Pinned minimal Alpine container image (reproducible, zero-drift, tamper-evident): the official multi-platform
# index digest of alpine:3.22 (3.22.8). The earlier pin named a digest Docker Hub does not have, so no sandbox could start.
PINNED_SANDBOX_IMAGE = "alpine@sha256:49340b346798875b5592e5d420241f2f9cfba5f47e62ebb1446a1b34734e898f"


class SandboxedShellTool(BaseTool):
    """Container-sandboxed shell execution tool."""

    def __init__(
        self,
        enabled: Optional[bool] = None,
        timeout_seconds: float = 10.0,
        working_dir: Optional[str] = None,
        image: Optional[str] = None,
        memory_limit: str = "512m",
        cpu_limit: int | float = 1,
        pids_limit: int = 128,
        user: str = "65534:65534",
        isolate_tenants: bool = False,
    ):
        super().__init__(
            name="shell_exec",
            description="Executes a command strictly inside an isolated Docker sandbox container.",
        )
        if enabled is None:
            self.enabled = os.getenv("CDM_SHELL_TOOL_ENABLED", "false").lower() in ("true", "1", "yes")
        else:
            self.enabled = bool(enabled)

        self.timeout_seconds = min(float(timeout_seconds), 30.0)
        self.working_dir = working_dir
        self.image = image or os.getenv("CDM_SANDBOX_IMAGE", PINNED_SANDBOX_IMAGE)
        if "@sha256:" not in self.image:
            raise ValueError(f"Sandbox image '{self.image}' must be pinned by sha256 digest.")
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.user = user
        self.isolate_tenants = isolate_tenants

    def validate_args(self, args: Dict[str, Any]) -> Optional[str]:
        base_err = super().validate_args(args)
        if base_err:
            return base_err
        if not args.get("command") or not isinstance(args.get("command"), str):
            return "Parameter 'command' is required and must be a non-empty string."
        return None

    def is_docker_available(self) -> bool:
        """Verify if Docker CLI and daemon are accessible."""
        try:
            res = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                text=True,
                timeout=3.0,
                shell=False,
            )
            return res.returncode == 0
        except Exception:
            return False

    def _run(self, args: Dict[str, Any], tenant_id: str) -> Dict[str, Any]:
        if not self.enabled:
            raise PermissionError(
                "Shell execution tool is disabled by default. "
                "Enable via explicit configuration (enabled=True or CDM_SHELL_TOOL_ENABLED=true)."
            )

        if not self.is_docker_available():
            raise RuntimeError(
                "Docker is unavailable: Docker daemon is not accessible in this environment. "
                "Shell execution strictly requires container isolation and refuses to execute on the host. "
                "The container runtime does not mount the host Docker socket for security isolation. "
                "Supported deployment requires host Docker access or a separate sandbox runner service."
            )

        cmd = args.get("command", "")
        if not cmd or not isinstance(cmd, str):
            raise ValueError("Parameter 'command' is required and must be a non-empty string.")

        # Generate unique container name for lifecycle tracking and hard kill
        container_id = f"cdm-sandbox-{uuid.uuid4().hex[:12]}"

        docker_args = [
            "docker", "run",
            "--name", container_id,
            "--rm",
            "--network", "none",
            "--read-only",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", self.memory_limit,
            f"--cpus={self.cpu_limit}",
            f"--pids-limit={self.pids_limit}",
            "--user", self.user,
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
        ]

        # The workspace is mounted read-only: a command can read the files there, never change or delete them on the
        # host. Found when the container tests first really ran: 'rm -rf /' in the sandbox deleted the host's files.
        # Scratch space is /tmp, inside the container; files are written through the file tool, not the shell.
        if self.working_dir:
            if self.isolate_tenants:
                from cdm.execution.tools.file_tool import get_tenant_sandbox_dir
                mount_dir = get_tenant_sandbox_dir(self.working_dir, tenant_id)
                docker_args.extend(["-v", f"{mount_dir}:/workspace:ro", "-w", "/workspace"])
            elif os.path.exists(self.working_dir):
                abs_dir = os.path.abspath(self.working_dir)
                docker_args.extend(["-v", f"{abs_dir}:/workspace:ro", "-w", "/workspace"])
            else:
                docker_args.extend(["-w", "/tmp"])
        else:
            docker_args.extend(["-w", "/tmp"])

        # Execute using argument lists only - no shell=True
        docker_args.extend([self.image, "sh", "-c", cmd])

        try:
            proc = subprocess.run(
                docker_args,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            return {
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:32768],
                "stderr": proc.stderr[:32768],
                "timed_out": False,
                "sandboxed": True,
            }
        except subprocess.TimeoutExpired:
            # Force kill the container by name
            subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, timeout=5.0, shell=False)
            return {
                "exit_code": -1,
                "stdout": "",
                "stderr": f"Execution timed out and container was forcibly terminated after {self.timeout_seconds}s.",
                "timed_out": True,
                "sandboxed": True,
            }
        except Exception:
            subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, timeout=5.0, shell=False)
            raise
