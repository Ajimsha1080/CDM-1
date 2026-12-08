"""Layer 1: any OpenAI-compatible chat API, chosen by a tenant (OpenAI, Groq, Together, Azure, vLLM, Ollama ...).

The address comes from a tenant, so the server must not be usable to reach its own network: every call resolves the
host again, refuses private, loopback and cloud-metadata addresses, connects to the address it checked, never
follows redirects and reads a bounded answer. An operator who runs a model inside their own network can allow
private addresses with CDM_LLM_ALLOW_PRIVATE_HOSTS=1; cloud-metadata addresses stay refused even then.
"""

import ipaddress
import os
import socket
import urllib.parse
from typing import Any, Dict, Optional, Tuple

import requests

from cdm.execution.tools.http_tool import PinnedHostSSLAdapter, is_blocked_ip_address
from cdm.llm.base import BaseLLMProvider, LLMProviderConfig
from cdm.llm.groq_provider import GroqProvider

MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_METADATA_HOSTS = {"169.254.169.254", "169.254.169.253", "fd00:ec2::254", "metadata.google.internal"}


def private_hosts_allowed() -> bool:
    return os.environ.get("CDM_LLM_ALLOW_PRIVATE_HOSTS", "").strip().lower() in ("1", "true", "yes")


def _is_metadata(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return False
    return str(ip) in _METADATA_HOSTS or ip.is_link_local


def check_endpoint(api_base: str, allow_private: Optional[bool] = None) -> Tuple[urllib.parse.ParseResult, str]:
    """Checks a tenant's API address and resolves it once. Returns the parsed address and the IP to connect to.

    Raises ValueError for an address that is malformed, and PermissionError for one that is not allowed.
    """
    allow_private = private_hosts_allowed() if allow_private is None else allow_private
    parsed = urllib.parse.urlparse((api_base or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("The API address must be a full http(s) address, such as https://api.openai.com/v1.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("The API address may not contain a user name, password, query or fragment.")
    host = parsed.hostname
    if host.lower() in _METADATA_HOSTS:
        raise PermissionError(f"Host '{host}' is a cloud-metadata address and is never allowed.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise PermissionError(f"Host '{host}' could not be resolved: {e}")
    ips = [info[4][0] for info in infos]
    if not ips:
        raise PermissionError(f"Host '{host}' has no address.")
    private = [ip for ip in ips if is_blocked_ip_address(ip)]
    if any(_is_metadata(ip) for ip in ips):
        raise PermissionError(f"Host '{host}' resolves to a cloud-metadata or link-local address.")
    if private and not allow_private:
        raise PermissionError(
            f"Host '{host}' resolves to a private or loopback address ({private[0]}). "
            "An operator can allow models inside their own network with CDM_LLM_ALLOW_PRIVATE_HOSTS=1."
        )
    if scheme == "http" and len(private) != len(ips):
        raise ValueError("Plain http is only allowed for a model inside your own network; use https.")
    return parsed, ips[0]


class OpenAICompatibleProvider(GroqProvider):
    """A tenant's own model behind an OpenAI-compatible /chat/completions API, called with the tenant's own key."""

    LABEL = "The tenant's LLM provider"

    def __init__(self, config: LLMProviderConfig, allow_private: Optional[bool] = None):
        if not config.api_base or not config.api_key or not config.model_name:
            raise ValueError("A tenant LLM needs an API address, a model name and an API key.")
        BaseLLMProvider.__init__(self, config=config)  # not GroqProvider's: no server-wide Groq key or address
        self.allow_private = private_hosts_allowed() if allow_private is None else allow_private
        check_endpoint(config.api_base, self.allow_private)
        self.api_base = config.api_base.strip().rstrip("/")
        self.api_key = config.api_key
        env_timeout = os.environ.get("CDM_LLM_TIMEOUT")
        self.timeout_seconds = float(env_timeout) if env_timeout else config.timeout_seconds
        self.max_rate_limit_waits = int(os.environ.get("CDM_LLM_RATE_LIMIT_WAITS", "8"))
        self.max_rate_limit_wait_seconds = float(os.environ.get("CDM_LLM_MAX_RATE_LIMIT_WAIT", "60"))

    def _send(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Any:
        # Checked again on every call: the host's address may have changed since the tenant saved it
        parsed, ip = check_endpoint(url, self.allow_private)
        host = parsed.hostname
        ip_in_url = f"[{ip}]" if ":" in ip else ip
        port = f":{parsed.port}" if parsed.port else ""
        pinned = urllib.parse.urlunparse((parsed.scheme, f"{ip_in_url}{port}", parsed.path, "", "", ""))
        with requests.Session() as session:
            session.trust_env = False  # a proxy set in the environment would reach the host itself
            if parsed.scheme == "https":
                session.mount(f"https://{ip_in_url}{port}", PinnedHostSSLAdapter(server_hostname=host))
            resp = session.post(
                pinned, json=payload, headers={**headers, "Host": f"{host}{port}"},
                timeout=self.timeout_seconds, allow_redirects=False, stream=True,
            )
            body = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                body.extend(chunk)
                if len(body) > MAX_RESPONSE_BYTES:
                    resp.close()
                    raise RuntimeError(f"{self.LABEL} sent an answer larger than {MAX_RESPONSE_BYTES} bytes.")
            resp._content = bytes(body)  # read in full and bounded; resp.json() and resp.text work as usual
            return resp
