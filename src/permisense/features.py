"""The 215 Drebin features: their names, categories and plain-English meaning.

Each app is a 0/1 vector over these features (does the app request this
permission, call this API, listen for this intent, contain this shell command?).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

PERMISSION = "Manifest Permission"
API = "API call signature"
INTENT = "Intent"
COMMAND = "Commands signature"

# Short notes for the features an analyst most often needs explained.
# They describe what a capability *allows*; none of them alone proves malice.
NOTES: dict[str, str] = {
    "SEND_SMS": "can send text messages (premium-SMS fraud is a classic Android malware payload)",
    "RECEIVE_SMS": "is notified of incoming texts (can intercept one-time passwords)",
    "READ_SMS": "can read the user's text messages",
    "WRITE_SMS": "can write or delete stored text messages (hide evidence of sent SMS)",
    "android.telephony.SmsManager": "uses the SMS-sending API in code",
    "android.telephony.gsm.SmsManager": "uses the old (deprecated) SMS-sending API, common in older malware",
    "sendMultipartTextMessage": "sends long SMS messages from code",
    "sendDataMessage": "sends binary SMS to a specific port",
    "abortBroadcast": "can stop other apps from seeing a broadcast, e.g. hide an incoming SMS",
    "READ_PHONE_STATE": "can read phone identifiers and call state",
    "TelephonyManager.getDeviceId": "reads the device IMEI (device fingerprinting)",
    "TelephonyManager.getSubscriberId": "reads the SIM's IMSI (subscriber identity)",
    "TelephonyManager.getLine1Number": "reads the phone number",
    "TelephonyManager.getSimSerialNumber": "reads the SIM serial number",
    "android.intent.action.BOOT_COMPLETED": "starts automatically when the phone boots (persistence)",
    "RECEIVE_BOOT_COMPLETED": "permission to start at boot (persistence)",
    "INSTALL_PACKAGES": "asks to install other apps silently (system-only permission)",
    "DELETE_PACKAGES": "asks to uninstall apps silently (system-only permission)",
    "PackageInstaller": "uses the package-installer API (can drop further apps)",
    "DexClassLoader": "loads extra code at runtime (can hide the real payload)",
    "PathClassLoader": "loads classes from a path at runtime",
    "URLClassLoader": "loads code from a URL at runtime",
    "defineClass": "defines new classes from raw bytes at runtime",
    "System.loadLibrary": "loads native (C/C++) code",
    "Runtime.exec": "runs shell commands",
    "Runtime.getRuntime": "gets the runtime object, usually to run shell commands",
    "ProcessBuilder": "starts operating-system processes",
    "createSubprocess": "starts a subprocess (often a root shell)",
    "chmod": "contains the 'chmod' command (changing file permissions, often before running an exploit)",
    "chown": "contains the 'chown' command",
    "mount": "contains the 'mount' command",
    "remount": "contains 'remount' (making /system writable, a rooting step)",
    "/system/bin": "references /system/bin (system binaries, often 'su')",
    "/system/app": "references /system/app (installing itself as a system app)",
    "Ljavax.crypto.Cipher": "uses encryption (legitimate, but also used to hide strings or by ransomware)",
    "Ljavax.crypto.spec.SecretKeySpec": "builds encryption keys",
    "Ljava.lang.Class.forName": "uses reflection to load classes by name (can hide API calls)",
    "Ljava.lang.Class.getMethod": "uses reflection to find methods by name",
    "INTERNET": "can use the internet",
    "WRITE_APN_SETTINGS": "can change mobile-network (APN) settings",
    "BIND_DEVICE_ADMIN": "asks to become a device administrator (hard to uninstall, can lock the phone)",
    "BIND_ACCESSIBILITY_SERVICE": "accessibility service (can read the screen and click for the user)",
    "SYSTEM_ALERT_WINDOW": "can draw over other apps (overlay phishing)",
    "READ_CONTACTS": "can read the contact list",
    "READ_CALL_LOG": "can read call history",
    "PROCESS_OUTGOING_CALLS": "can see and redirect outgoing calls",
    "android.intent.action.NEW_OUTGOING_CALL": "is notified of every outgoing call",
    "CALL_PHONE": "can place phone calls without the dialer",
    "RECORD_AUDIO": "can record audio",
    "CAMERA": "can use the camera",
    "ACCESS_FINE_LOCATION": "can read precise GPS location",
    "ACCESS_COARSE_LOCATION": "can read approximate location",
    "READ_HISTORY_BOOKMARKS": "can read browser history and bookmarks",
    "WRITE_HISTORY_BOOKMARKS": "can change browser bookmarks (inject phishing links)",
    "GET_ACCOUNTS": "can list the accounts on the phone",
    "USE_CREDENTIALS": "can request account auth tokens",
    "MASTER_CLEAR": "asks to factory-reset the device (system-only)",
    "REBOOT": "asks to reboot the device (system-only)",
    "KILL_BACKGROUND_PROCESSES": "can kill other apps' processes (e.g. security apps)",
    "GET_TASKS": "can see which apps are running (overlay attacks)",
    "DISABLE_KEYGUARD": "can disable the lock screen",
    "WRITE_SECURE_SETTINGS": "asks to change secure system settings (system-only)",
    "transact": "uses Binder IPC, typical of ordinary, well-structured apps",
    "bindService": "binds to services, typical of ordinary apps (e.g. billing, Play services)",
    "onServiceConnected": "uses bound services, typical of ordinary apps",
}

# System-level permissions a normal third-party app cannot actually be granted.
SYSTEM_ONLY = {
    "INSTALL_PACKAGES", "DELETE_PACKAGES", "MASTER_CLEAR", "REBOOT", "WRITE_SECURE_SETTINGS",
    "MOUNT_FORMAT_FILESYSTEMS", "MOUNT_UNMOUNT_FILESYSTEMS", "DEVICE_POWER", "HARDWARE_TEST",
    "SET_TIME", "STATUS_BAR", "INTERNAL_SYSTEM_WINDOW", "READ_FRAME_BUFFER", "ACCESS_SURFACE_FLINGER",
    "UPDATE_DEVICE_STATS", "WRITE_GSERVICES", "BROADCAST_SMS", "BROADCAST_WAP_PUSH", "CALL_PRIVILEGED",
    "MODIFY_PHONE_STATE", "SET_ACTIVITY_WATCHER", "SET_PROCESS_LIMIT", "CHANGE_COMPONENT_ENABLED_STATE",
    "CLEAR_APP_USER_DATA", "DELETE_CACHE_FILES", "INSTALL_LOCATION_PROVIDER", "CONTROL_LOCATION_UPDATES",
    "DUMP", "READ_LOGS", "BATTERY_STATS", "SET_PREFERRED_APPLICATIONS", "CHANGE_CONFIGURATION",
}


@dataclass(frozen=True)
class Feature:
    index: int
    name: str
    category: str

    @property
    def note(self) -> str | None:
        return NOTES.get(self.name)

    def describe(self) -> str:
        kind = {PERMISSION: "permission", API: "API", INTENT: "intent", COMMAND: "command"}.get(
            self.category, self.category
        )
        text = f"{self.name} [{kind}]"
        extra = self.note
        if self.name in SYSTEM_ONLY:
            extra = (extra + "; " if extra else "") + "system-only: a normal app cannot be granted this"
        return f"{text}: {extra}" if extra else text


class FeatureCatalog:
    """Ordered list of features, matching the columns of the feature matrix."""

    def __init__(self, features: Sequence[Feature]):
        self.features = list(features)
        self._by_name = {f.name: f for f in self.features}

    def __len__(self) -> int:
        return len(self.features)

    def __iter__(self):
        return iter(self.features)

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]

    def get(self, name: str) -> Feature | None:
        return self._by_name.get(name)

    def vector(self, names: Iterable[str], strict: bool = False) -> np.ndarray:
        """Turn a list of feature names into a 0/1 vector."""
        vec = np.zeros(len(self), dtype=np.uint8)
        unknown = []
        for name in names:
            f = self._by_name.get(name)
            if f is None:
                unknown.append(name)
            else:
                vec[f.index] = 1
        if strict and unknown:
            raise KeyError(f"unknown features: {', '.join(sorted(unknown))}")
        return vec

    def present(self, vector: Sequence[int] | np.ndarray) -> list[Feature]:
        arr = np.asarray(vector)
        return [self.features[i] for i in np.flatnonzero(arr)]

    def to_dict(self) -> list[dict]:
        return [
            {"index": f.index, "name": f.name, "category": f.category, "note": f.note,
             "system_only": f.name in SYSTEM_ONLY}
            for f in self.features
        ]

    @classmethod
    def from_csv(cls, categories_csv: Path, column_order: Sequence[str]) -> "FeatureCatalog":
        cats: dict[str, str] = {}
        with open(categories_csv, newline="", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if len(row) >= 2:
                    cats[row[0].strip()] = row[1].strip()
        return cls([Feature(i, n, cats.get(n, API)) for i, n in enumerate(column_order)])
