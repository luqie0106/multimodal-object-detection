"""Frozen user authorization, restricted to the original durable service."""
from pathlib import Path

AUTH = "Sentinel_27e4ed2cb0088191bce6290d00975ecc"
AUTH_QUOTE = "真实 C3 权重与入口准入通过后按35 GPU分钟／60 CPU核分钟／55墙钟分钟登记。"
UNIT = "mmd-hpr-dc-20261217a.service"


def in_authorized_service():
    p=Path("/proc/self/cgroup")
    return p.is_file() and any(UNIT in line.split("/") for line in p.read_text().splitlines())

