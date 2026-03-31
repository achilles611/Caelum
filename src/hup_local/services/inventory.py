from __future__ import annotations

from typing import Any


class InventoryService:
    """Summarizes the device and storage footprint from config."""

    def summarize(self, raw_config: dict[str, Any]) -> list[str]:
        devices = raw_config.get("devices", {})
        storage = raw_config.get("storage", {})

        lines: list[str] = []
        for device_name, metadata in devices.items():
            role = metadata.get("role", "unknown-role")
            cameras = metadata.get("cameras", [])
            camera_text = ", ".join(cameras) if cameras else "no cameras listed"
            lines.append(f"{device_name}: {role}; cameras={camera_text}")

        for drive in storage.get("external_drives", []):
            label = drive.get("label", "unknown-drive")
            purpose = drive.get("purpose", "unspecified")
            lines.append(f"storage {label}: {purpose}")

        return lines
