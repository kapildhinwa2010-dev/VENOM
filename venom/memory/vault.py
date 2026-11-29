"""Encrypted memory at rest (#18).

`Vault` wraps a persisted memory blob in passphrase encryption so that a
fact file on disk is not readable by anything that merely finds it: key
derivation is PBKDF2-HMAC-SHA256 (200,000 iterations, 16-byte salt),
encryption is a SHA-256 counter-block keystream, and integrity is an
HMAC-SHA256 over the whole sealed envelope. A tampered envelope refuses
to open (returns `{"ok": False, "reason": "bad_mac"}`), the same
quarantine-on-tamper stance the plaintext blob takes.

HONEST LIMITS - read this before trusting it:
  * this is a purpose-built stdlib construction, NOT an audited cipher
    suite. It defends a memory file against casual reading and tampering;
    it does not claim to survive a motivated cryptanalyst. For real
    threat models, encrypt the whole disk or use a vetted library.
  * the passphrase is the whole story - no strength meter, no lockout.
  * memory contents are only protected at REST. While a session runs,
    facts live in process memory as plaintext.

Usage:
    store.save_vault(path, passphrase)
    store = MemoryStore.from_vault(path, passphrase)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
from typing import Any, Dict

__all__ = ["Vault", "open_vault"]

MAGIC = "VENOMVAULT1"
PBKDF2_ITERATIONS = 200_000
SALT_BYTES = 16


def _keystream_xor(key: bytes, data: bytes) -> bytes:
    """SHA-256 counter-block stream: block_i = SHA256(key || counter_i)."""
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        block = hashlib.sha256(key + counter.to_bytes(8, "big")).digest()
        chunk = block[: min(32, len(data) - len(out))]
        out.extend(b ^ c for b, c in zip(data[len(out):len(out) + len(chunk)], chunk))
        counter += 1
    return bytes(out)


class Vault:
    """Seal/open a JSON blob with a passphrase. Pure stdlib."""

    def __init__(self, passphrase: str, iterations: int = PBKDF2_ITERATIONS):
        if not passphrase or not isinstance(passphrase, str):
            raise ValueError("passphrase must be a non-empty string")
        if iterations < 1_000:
            raise ValueError("iterations must be >= 1000 (a weakened KDF is a lie)")
        self._passphrase = passphrase
        self.iterations = int(iterations)

    def _keys(self, salt: bytes) -> tuple:
        material = hashlib.pbkdf2_hmac(
            "sha256", self._passphrase.encode("utf-8"), salt, self.iterations)
        return material[:32], material[32:64]

    def seal(self, blob: Dict[str, Any]) -> Dict[str, Any]:
        """Encrypt a JSON-serialisable dict into an envelope dict.

        Returns a dict (not bytes) so the caller can persist it with the
        same json.dump path as a plaintext blob.
        """
        plaintext = json.dumps(blob, sort_keys=True, default=str).encode("utf-8")
        salt = secrets.token_bytes(SALT_BYTES)
        enc_key, mac_key = self._keys(salt)
        nonce = secrets.token_bytes(16)
        ciphertext = _keystream_xor(enc_key + nonce, plaintext)
        header = MAGIC.encode("ascii") + salt + nonce
        mac = hmac.new(mac_key, header + ciphertext, hashlib.sha256).hexdigest()
        return {
            "vault": True,
            "magic": MAGIC,
            "kdf": "pbkdf2_hmac_sha256",
            "iterations": self.iterations,
            "salt": salt.hex(),
            "nonce": nonce.hex(),
            "mac": mac,
            "ciphertext": ciphertext.hex(),
        }

    def open(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        """Open an envelope. Tampering returns an error dict, never data.

        The MAC is checked BEFORE any decryption: a wrong passphrase and a
        tampered file both come back as `{"ok": False, "reason": "bad_mac"}`
        - the envelope does not reveal which one it was.
        """
        if not envelope.get("vault") or envelope.get("magic") != MAGIC:
            return {"ok": False, "reason": "not_a_vault",
                    "note": "this file is not a VENOM vault envelope"}
        try:
            salt = bytes.fromhex(envelope["salt"])
            nonce = bytes.fromhex(envelope["nonce"])
            ciphertext = bytes.fromhex(envelope["ciphertext"])
        except (KeyError, ValueError):
            return {"ok": False, "reason": "malformed_envelope"}
        _, mac_key = self._keys(salt)
        header = MAGIC.encode("ascii") + salt + nonce
        expected = hmac.new(mac_key, header + ciphertext, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, envelope.get("mac", "")):
            return {"ok": False, "reason": "bad_mac",
                    "note": "wrong passphrase, or the file was tampered with - "
                            "the envelope does not say which"}
        enc_key, _ = self._keys(salt)
        plaintext = _keystream_xor(enc_key + nonce, ciphertext)
        try:
            return {"ok": True, "blob": json.loads(plaintext.decode("utf-8"))}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"ok": False, "reason": "bad_mac",
                    "note": "decryption produced garbage - almost certainly a "
                            "wrong passphrase"}

    def save(self, blob: Dict[str, Any], path: str) -> None:
        """Seal and write atomically (tmp file + os.replace)."""
        envelope = self.seal(blob)
        directory = os.path.dirname(os.path.abspath(path)) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".vault.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(envelope, fh, indent=2, default=str)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


def open_vault(path: str, passphrase: str) -> Dict[str, Any]:
    """Load a vault file and open it. See Vault.open for the error contract."""
    with open(path, encoding="utf-8") as fh:
        envelope = json.load(fh)
    return Vault(passphrase).open(envelope)
