"""
Multi-account management and credential sandboxing for KaggleFleet.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from . import config
from .auth_probe import classify_auth_probe
from .models import Account, utc_now_iso
from .storage import StorageEngine


def _locked(method):
    """Run an accounts.json read-modify-write under the storage transaction lock."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.storage.transaction():
            return method(self, *args, **kwargs)
    return wrapper


class AccountManager:
    """Manages multi-account credentials, isolated execution environments, and symlinking."""

    QUOTA_CACHE_TTL_SECONDS = 300
    QUOTA_CACHE_SCHEMA_VERSION = 1

    def __init__(
        self,
        storage: StorageEngine | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self.storage = storage or StorageEngine(base_dir=base_dir)
        self.base_dir = self.storage.base_dir
        self.envs_dir = self.base_dir / "envs"
        self.active_symlink = self.base_dir / "active"
        self.quota_cache_file = self.base_dir / "quota_cache.json"
        self._link_logins: dict[str, dict] = {}     # session id -> pending link sign-in
        self._ensure_setup()

    @staticmethod
    def _parse_quota_hours(value: Any) -> float:
        """Parse Kaggle quota values such as '24.17h' into hours."""
        if isinstance(value, bool):
            raise ValueError("Invalid quota hour value.")
        if isinstance(value, (int, float)):
            hours = float(value)
        elif isinstance(value, str):
            match = re.fullmatch(
                r"\s*(\d+(?:\.\d+)?)\s*h\s*", value, re.IGNORECASE
            )
            if not match:
                raise ValueError("Invalid Kaggle quota hour format.")
            hours = float(match.group(1))
        else:
            raise ValueError("Invalid Kaggle quota hour type.")

        if not math.isfinite(hours) or hours < 0:
            raise ValueError("Kaggle quota hours must be finite and non-negative.")
        return round(hours, 2)

    @classmethod
    def _parse_quota_output(cls, raw: str) -> dict[str, dict[str, Any]]:
        """Validate and normalize `kaggle quota --format json` output."""
        payload = json.loads(raw)
        if not isinstance(payload, list):
            raise ValueError("Kaggle quota response must be a JSON list.")

        resources: dict[str, dict[str, Any]] = {}
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError("Invalid Kaggle quota resource.")

            name = str(item.get("resource", "")).strip().upper()
            if name not in ("GPU", "TPU"):
                continue
            if name in resources:
                raise ValueError(f"Duplicate Kaggle quota resource: {name}")

            refresh_at = item.get("refreshAt") or item.get("refresh_at")
            if not isinstance(refresh_at, str) or not refresh_at.strip():
                raise ValueError(f"Missing refresh time for {name} quota.")

            # Validate the timestamp but preserve the source representation.
            datetime.fromisoformat(refresh_at.strip().replace("Z", "+00:00"))

            resources[name] = {
                "used_hours": cls._parse_quota_hours(item.get("used")),
                "remaining_hours": cls._parse_quota_hours(item.get("remaining")),
                "total_hours": cls._parse_quota_hours(item.get("total")),
                "refresh_at": refresh_at.strip(),
            }

        if "GPU" not in resources:
            raise ValueError("Kaggle quota response does not contain GPU quota.")

        return resources

    def _quota_cache_document(self) -> dict[str, Any]:
        """Load the private, schema-versioned quota cache safely."""
        document = self.storage._safe_read(
            self.quota_cache_file,
            lambda: {
                "schema_version": self.QUOTA_CACHE_SCHEMA_VERSION,
                "accounts": {},
            },
            strict=True,
        )
        if (
            document.get("schema_version") != self.QUOTA_CACHE_SCHEMA_VERSION
            or not isinstance(document.get("accounts"), dict)
        ):
            raise RuntimeError("Kaggle quota cache has an invalid structure.")
        return document

    def _read_quota_snapshot(self, account_id: str) -> dict[str, Any] | None:
        with self.storage.transaction():
            document = self._quota_cache_document()
            snapshot = document["accounts"].get(account_id)

        if not isinstance(snapshot, dict):
            return None
        if not isinstance(snapshot.get("resources"), dict):
            return None
        if not isinstance(snapshot.get("fetched_at"), str):
            return None
        return snapshot

    def _save_quota_snapshot(
        self, account_id: str, snapshot: dict[str, Any]
    ) -> None:
        with self.storage.transaction():
            document = self._quota_cache_document()
            document["accounts"][account_id] = snapshot
            self.storage._atomic_write(
                self.quota_cache_file, document, mode=0o600
            )

    @staticmethod
    def _quota_response(
        snapshot: dict[str, Any] | None,
        status: str,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "source": "kaggle",
            "status": status,
            "fetched_at": snapshot.get("fetched_at") if snapshot else None,
            "resources": snapshot.get("resources", {}) if snapshot else {},
            "error": error,
        }

    def get_actual_quota(
        self,
        account_id: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """
        Get account-level GPU/TPU quota from Kaggle.

        Successful snapshots are cached per account for five minutes. If a
        refresh fails, the last successful snapshot is returned as stale.
        Fleet job estimates are deliberately not substituted for Kaggle data.
        """
        account = self.get_account(account_id)
        if not account:
            raise ValueError(f"Account '{account_id}' not found.")

        now = datetime.now(UTC)
        cached = None

        try:
            cached = self._read_quota_snapshot(account.id)
        except (OSError, RuntimeError, TypeError, ValueError):
            # An unsafe or damaged cache must never be trusted.
            cached = None

        if cached is not None and not force_refresh:
            try:
                fetched_at = datetime.fromisoformat(
                    cached["fetched_at"].replace("Z", "+00:00")
                )
                if fetched_at.tzinfo is None:
                    fetched_at = fetched_at.replace(tzinfo=UTC)
                age = (now - fetched_at).total_seconds()
                if 0 <= age < self.QUOTA_CACHE_TTL_SECONDS:
                    return self._quota_response(cached, "fresh")
            except (TypeError, ValueError):
                cached = None

        try:
            proc = self.run_kaggle(
                account, ["quota", "--format", "json"], timeout=60
            )
            if proc.returncode != 0:
                raise RuntimeError("Kaggle quota command returned an error.")

            resources = self._parse_quota_output(proc.stdout or "")
            snapshot = {
                "fetched_at": now.isoformat(),
                "resources": resources,
            }

            # A cache write failure does not invalidate a successful live result.
            try:
                self._save_quota_snapshot(account.id, snapshot)
            except (OSError, RuntimeError, TypeError, ValueError):
                pass

            return self._quota_response(snapshot, "fresh")

        except Exception:
            if cached is not None:
                return self._quota_response(
                    cached,
                    "stale",
                    "Kaggle refresh failed; showing the last successful snapshot.",
                )
            return self._quota_response(
                None,
                "unavailable",
                "Kaggle quota is currently unavailable for this account.",
            )

    def _ensure_setup(self) -> None:
        """Initialize directory layout."""
        self.envs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(self.envs_dir, 0o700)
        except OSError:
            pass

    def _sync_env_credentials(self, account: Account) -> Path:
        """Write isolated Kaggle credentials into <state dir>/envs/<acc_id>/."""
        acc_env_dir = self.envs_dir / account.id
        acc_env_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(acc_env_dir, 0o700)
        except OSError:
            pass

        if account.auth_type == "oauth_token":
            cred_file = acc_env_dir / "credentials.json"
            cred_data = dict(account.credentials)
            if "username" not in cred_data:
                cred_data["username"] = account.username
            # The Kaggle CLI refreshes the access token in place, so the file
            # can be newer than the stored copy. Only overwrite it when the
            # refresh token itself changed (a new login) or it is missing.
            current = self._read_json(cred_file)
            if current.get("refresh_token") != cred_data.get("refresh_token"):
                with open(cred_file, "w", encoding="utf-8") as f:
                    json.dump(cred_data, f, indent=2)
                try:
                    os.chmod(cred_file, 0o600)
                except OSError:
                    pass
        else:
            # Default to api_key (kaggle.json)
            cred_file = acc_env_dir / "kaggle.json"
            key = account.credentials.get("key", "")
            with open(cred_file, "w", encoding="utf-8") as f:
                json.dump({"username": account.username, "key": key}, f, indent=2)
            try:
                os.chmod(cred_file, 0o600)
            except OSError:
                pass

        self._ensure_private_home(acc_env_dir)
        return acc_env_dir

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _ensure_private_home(acc_env_dir: Path) -> Path:
        """
        Give the account its own HOME whose ~/.kaggle points at its env dir.

        The Kaggle SDK (kagglesdk 0.1.x) loads and saves OAuth credentials at
        the hard-coded path ~/.kaggle/credentials.json and ignores
        KAGGLE_CONFIG_DIR. Without a per-account HOME, every OAuth account
        silently runs as whoever is logged in to the real ~/.kaggle.
        """
        home = acc_env_dir / "home"
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        link = home / ".kaggle"
        if link.is_symlink() and Path(os.readlink(link)) == acc_env_dir:
            return home
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        os.symlink(acc_env_dir, link)
        return home

    @_locked
    def pull_refreshed_credentials(self, account: Account) -> None:
        """Copy CLI-refreshed OAuth tokens from the env dir back into storage."""
        if account.auth_type != "oauth_token":
            return
        on_disk = self._read_json(self.envs_dir / account.id / "credentials.json")
        if on_disk.get("refresh_token") and on_disk != account.credentials:
            doc = self.storage.load_accounts()
            for a in doc.get("accounts", []):
                if a.get("id") == account.id:
                    a["credentials"] = on_disk
                    break
            self.storage.save_accounts(doc)

    def _update_active_symlink(self, account_id: str | None) -> None:
        """Atomically update the active symlink to point to the active account env."""
        if not account_id:
            if self.active_symlink.is_symlink() or self.active_symlink.exists():
                try:
                    self.active_symlink.unlink()
                except OSError:
                    pass
            return

        target_dir = self.envs_dir / account_id
        if not target_dir.exists():
            return

        tmp_symlink = self.base_dir / f".active_tmp_{uuid.uuid4().hex[:6]}"
        try:
            os.symlink(target_dir, tmp_symlink)
            os.replace(tmp_symlink, self.active_symlink)
        except OSError:
            if tmp_symlink.exists():
                try:
                    tmp_symlink.unlink()
                except OSError:
                    pass
            # Fallback to direct symlink
            if self.active_symlink.is_symlink() or self.active_symlink.exists():
                try:
                    self.active_symlink.unlink()
                except OSError:
                    pass
            try:
                os.symlink(target_dir, self.active_symlink)
            except OSError:
                pass

    def list_accounts(self) -> list[Account]:
        """List all configured accounts."""
        doc = self.storage.load_accounts()
        return [Account.from_dict(a) for a in doc.get("accounts", [])]

    def get_active_account_id(self) -> str | None:
        """Get the ID of the currently active account."""
        doc = self.storage.load_accounts()
        return doc.get("active_account_id")

    def get_active_account(self) -> Account | None:
        """Get the Account model of the currently active account."""
        active_id = self.get_active_account_id()
        if not active_id:
            return None
        return self.get_account(active_id)

    def get_account(self, id_or_username: str) -> Account | None:
        """Find an account by its unique ID or username."""
        accounts = self.list_accounts()
        for acc in accounts:
            if acc.id == id_or_username or acc.username.lower() == id_or_username.lower():
                return acc
        return None

    @_locked
    def add_account(
        self,
        label: str,
        username: str,
        auth_type: str = "api_key",
        credentials: dict[str, Any] | None = None,
        make_active: bool = False,
        quota_notes: str = "30h weekly GPU",
        notes: str = "",
        account_id: str | None = None,
    ) -> Account:
        """Register a new Kaggle account and initialize its environment."""
        username = username.strip()
        if not username:
            raise ValueError("Username cannot be empty")

        clean_slug = "".join(c if c.isalnum() else "_" for c in username.lower())
        uid = account_id or f"acc_{clean_slug}_{uuid.uuid4().hex[:6]}"

        account = Account(
            id=uid,
            label=label or username,
            username=username,
            auth_type=auth_type,
            credentials=credentials or {},
            created_at=utc_now_iso(),
            last_used_at=None,
            status="valid",
            quota_notes=quota_notes,
            notes=notes,
        )

        # Write credentials to sandbox environment
        self._sync_env_credentials(account)

        # Update storage
        doc = self.storage.load_accounts()
        accounts_list = doc.get("accounts", [])

        # Remove existing if same ID
        accounts_list = [a for a in accounts_list if a.get("id") != account.id]
        accounts_list.append(account.to_dict())
        doc["accounts"] = accounts_list

        # If first account or make_active requested, set active
        if make_active or not doc.get("active_account_id") or len(accounts_list) == 1:
            doc["active_account_id"] = account.id
            self._update_active_symlink(account.id)

        self.storage.save_accounts(doc)
        return account

    @_locked
    def restore_accounts(
        self,
        records: list[dict[str, Any]],
        overwrite: bool = False,
        active_id: str | None = None,
    ) -> dict[str, list[str]]:
        """
        Add accounts from a decrypted migration bundle (see `account_bundle`).

        An account whose username is already here is skipped unless `overwrite`,
        which replaces its credentials but keeps its id (and so its job history).
        Restored accounts get status "untested": tokens in an older bundle may
        have been refreshed (and the old ones revoked) on the source machine since.
        Returns {"added", "replaced", "skipped"} as lists of usernames.
        """
        doc = self.storage.load_accounts()
        stored = doc.setdefault("accounts", [])
        result: dict[str, list[str]] = {"added": [], "replaced": [], "skipped": []}
        restored_ids: dict[str, str] = {}             # bundle id -> id here
        for rec in records:
            incoming = Account.from_dict(rec)
            match = next((a for a in stored
                          if a.get("username", "").lower() == incoming.username.lower()), None)
            if match is not None:
                if not overwrite:
                    result["skipped"].append(incoming.username)
                    continue
                old_type = match.get("auth_type")
                match["auth_type"] = incoming.auth_type
                match["credentials"] = dict(incoming.credentials)
                match["status"] = "untested"
                account = Account.from_dict(match)
                result["replaced"].append(incoming.username)
            else:
                taken = {a.get("id") for a in stored}
                if not incoming.id or incoming.id in taken:
                    slug = "".join(c if c.isalnum() else "_" for c in incoming.username.lower())
                    incoming.id = f"acc_{slug}_{uuid.uuid4().hex[:6]}"
                incoming.status = "untested"
                old_type = None
                account = incoming
                stored.append(account.to_dict())
                result["added"].append(incoming.username)
            if rec.get("id"):
                restored_ids[rec["id"]] = account.id
            env_dir = self.envs_dir / account.id
            if old_type and old_type != account.auth_type:
                # A credential file of the old kind would shadow the restored one.
                stale = env_dir / ("kaggle.json" if old_type == "api_key" else "credentials.json")
                if stale.exists():
                    stale.unlink()
            if account.auth_type == "oauth_token":
                # Replace the on-disk token even if the refresh token is unchanged.
                cred_file = env_dir / "credentials.json"
                if cred_file.exists():
                    cred_file.unlink()
            self._sync_env_credentials(account)

        if not doc.get("active_account_id") and stored:
            wanted = restored_ids.get(active_id or "")
            doc["active_account_id"] = wanted or stored[0]["id"]
            self._update_active_symlink(doc["active_account_id"])
        self.storage.save_accounts(doc)
        return result

    @_locked
    def update_account(
        self,
        id_or_username: str,
        label: str | None = None,
        credentials: dict[str, Any] | None = None,
        quota_notes: str | None = None,
        notes: str | None = None,
        status: str | None = None,
    ) -> Account | None:
        """Update existing account fields."""
        doc = self.storage.load_accounts()
        accounts_list = doc.get("accounts", [])
        target_dict = None
        for a in accounts_list:
            if a.get("id") == id_or_username or a.get("username", "").lower() == id_or_username.lower():
                target_dict = a
                break

        if not target_dict:
            return None

        if label is not None:
            target_dict["label"] = label
        if credentials is not None:
            target_dict["credentials"] = credentials
        if quota_notes is not None:
            target_dict["quota_notes"] = quota_notes
        if notes is not None:
            target_dict["notes"] = notes
        if status is not None:
            target_dict["status"] = status

        account = Account.from_dict(target_dict)
        if credentials is not None:
            self._sync_env_credentials(account)

        self.storage.save_accounts(doc)
        return account

    @_locked
    def set_active_account(self, id_or_username: str) -> Account:
        """Switch active account and update the <state dir>/active symlink."""
        account = self.get_account(id_or_username)
        if not account:
            raise ValueError(f"Account '{id_or_username}' not found")

        doc = self.storage.load_accounts()
        doc["active_account_id"] = account.id
        self.storage.save_accounts(doc)
        self._update_active_symlink(account.id)
        return account

    @_locked
    def delete_account(self, id_or_username: str) -> bool:
        """Delete an account and cleanup its environment."""
        account = self.get_account(id_or_username)
        if not account:
            return False

        doc = self.storage.load_accounts()
        doc["accounts"] = [a for a in doc.get("accounts", []) if a.get("id") != account.id]

        if doc.get("active_account_id") == account.id:
            remaining = doc["accounts"]
            doc["active_account_id"] = remaining[0]["id"] if remaining else None
            self._update_active_symlink(doc["active_account_id"])

        self.storage.save_accounts(doc)

        # Cleanup environment directory
        acc_env_dir = self.envs_dir / account.id
        if acc_env_dir.exists():
            shutil.rmtree(acc_env_dir, ignore_errors=True)

        return True

    def get_env_for_account(self, id_or_username: str | None = None) -> dict[str, str]:
        """Construct isolated environment variables for Kaggle subprocess execution."""
        if id_or_username:
            account = self.get_account(id_or_username)
        else:
            account = self.get_active_account()

        if not account:
            raise ValueError(
                f"No active or matching account found for '{id_or_username or 'active'}'"
            )

        env = os.environ.copy()
        acc_env_dir = self.envs_dir / account.id

        # Make sure credentials file (and the private HOME) are present
        self._sync_env_credentials(account)

        env["KAGGLE_CONFIG_DIR"] = str(acc_env_dir)
        # The SDK resolves ~/.kaggle/credentials.json and ~/.kaggle/access_token
        # from HOME, so HOME must be per-account too (see _ensure_private_home).
        real_home = str(Path.home())
        env["HOME"] = str(acc_env_dir / "home")
        # A host-level token outranks every other auth method in the CLI and
        # would make every account act as the host user.
        env.pop("KAGGLE_API_TOKEN", None)

        if account.auth_type == "api_key":
            env["KAGGLE_USERNAME"] = account.username
            key = account.credentials.get("key", "")
            if key:
                env["KAGGLE_KEY"] = key
            else:
                env.pop("KAGGLE_KEY", None)
        else:
            # Legacy key auth outranks OAuth and needs username AND key: clear
            # the key so a host KAGGLE_KEY cannot hijack this account. The
            # username alone is inert, and pinning it overrides a host value.
            env.pop("KAGGLE_KEY", None)
            env["KAGGLE_USERNAME"] = account.username

        # Ensure standard binary search paths are available in PATH
        path_elements = env.get("PATH", "").split(os.pathsep)
        user_local_bin = str(Path(real_home) / ".local" / "bin")
        for p in [user_local_bin, "/usr/local/bin", "/usr/bin", "/bin"]:
            if p not in path_elements:
                path_elements.insert(0, p)
        env["PATH"] = os.pathsep.join(path_elements)

        return env

    # Alias for API compatibility across test runners and CLI callers
    get_process_env = get_env_for_account

    @staticmethod
    def _username_from_config_output(output: str) -> str | None:
        for line in output.splitlines():
            line = line.strip()
            if line.startswith("- username:"):
                name = line.split(":", 1)[1].strip()
                return name if name and name.casefold() != "none" else None
        return None

    def _restore_status_after_successful_cli(
        self, account: Account, args: list[str], proc: subprocess.CompletedProcess,
    ) -> None:
        """Restore a non-valid status only after a successful command and identity check.

        A successful API call proves that Kaggle accepted some credentials, not
        necessarily credentials for this account.  Verify the configured
        username before clearing an earlier invalid/untested status.
        """
        current = self.get_account(account.id)
        if not current or current.status == "valid":
            return

        identity_proc = proc if args[:2] == ["config", "view"] else None
        if identity_proc is None:
            try:
                env = self.get_env_for_account(current.id)
                try:
                    identity_proc = subprocess.run(
                        [config.kaggle_bin(), "config", "view"],
                        env=env, capture_output=True, text=True, timeout=30,
                    )
                finally:
                    self.pull_refreshed_credentials(current)
            except Exception:
                return

        if identity_proc.returncode != 0:
            return
        output = (identity_proc.stdout or "") + "\n" + (identity_proc.stderr or "")
        actual = self._username_from_config_output(output)
        if not actual:
            return
        if actual.casefold() != current.username.casefold():
            self.update_account(current.id, status="invalid")
            return
        self.update_account(current.id, status="valid")

    def run_kaggle(
        self,
        account: Account,
        args: list[str],
        timeout: int = 60,
    ) -> subprocess.CompletedProcess:
        """Run a `kaggle ...` command, persist refreshed tokens and sync verified status."""
        env = self.get_env_for_account(account.id)
        try:
            proc = subprocess.run(
                [config.kaggle_bin(), *args], env=env, capture_output=True, text=True, timeout=timeout,
            )
        finally:
            self.pull_refreshed_credentials(account)
        if proc.returncode == 0:
            self._restore_status_after_successful_cli(account, args, proc)
        return proc

    @contextmanager
    def stream_kaggle(
        self, account: Account, args: list[str]
    ) -> Iterator[subprocess.Popen]:
        """Stream a Kaggle CLI command and always clean up its local process."""
        env = self.get_env_for_account(account.id)
        proc = subprocess.Popen(
            [config.kaggle_bin(), *args],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        try:
            yield proc
        finally:
            try:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                finally:
                    self.pull_refreshed_credentials(account)

    def whoami(self, id_or_username: str | None = None) -> tuple[str | None, str]:
        """Return (authenticated username, raw output) via `kaggle config view`."""
        account = self.get_account(id_or_username) if id_or_username else self.get_active_account()
        if not account:
            return None, "No account specified or currently active."
        proc = self.run_kaggle(account, ["config", "view"], timeout=30)
        out = (proc.stdout or "") + (proc.stderr or "")
        return self._username_from_config_output(out), out

    def test_account(self, id_or_username: str | None = None) -> tuple[bool, str]:
        """Test Kaggle authentication by running `kaggle kernels list --mine`."""
        if id_or_username:
            account = self.get_account(id_or_username)
        else:
            account = self.get_active_account()

        if not account:
            return False, "No account specified or currently active."

        try:
            proc = self.run_kaggle(
                account, ["kernels", "list", "--mine", "--page-size", "1"], timeout=30,
            )

            if proc.returncode == 0:
                # A working login is not enough: it must be THIS account's.
                # A leaked host credential authenticates fine as someone else.
                actual, _ = self.whoami(account.id)
                if actual and actual.lower() != account.username.lower():
                    self.update_account(account.id, status="invalid")
                    return False, (
                        f"Authenticated as '{actual}', not '{account.username}'. "
                        "Credentials are leaking between accounts."
                    )
                self.update_account(
                    account.id,
                    status="valid",
                )
                self._touch_last_used(account.id)
                return True, f"Authentication successful for user '{account.username}'"
            else:
                err_msg = (proc.stderr or proc.stdout or "Kaggle CLI returned a non-zero exit code.").strip()
                state = classify_auth_probe(proc.returncode, err_msg)
                if state == "invalid":
                    self.update_account(account.id, status="invalid")
                    return False, f"Authentication rejected by Kaggle: {err_msg}"
                return False, (
                    "Authentication could not be verified; account status was left unchanged. "
                    f"Kaggle CLI output: {err_msg}"
                )
        except Exception as e:
            return False, (
                "Validation could not be completed; account status was left unchanged. "
                f"{type(e).__name__}: {e}"
            )

    @_locked
    def _touch_last_used(self, account_id: str) -> None:
        doc = self.storage.load_accounts()
        for a in doc.get("accounts", []):
            if a.get("id") == account_id:
                a["last_used_at"] = utc_now_iso()
                break
        self.storage.save_accounts(doc)

    def login_oauth(
        self,
        label: str | None = None,
        make_active: bool = False,
        no_browser: bool = False,
        timeout: int = 600,
    ) -> Account:
        """
        Add an account through Kaggle's browser OAuth login, fully sandboxed.

        `kaggle auth login` runs with HOME set to a fresh sandbox, so the token
        lands there and never touches (or replaces) the real ~/.kaggle login.
        The consent page opens in the user's normal browser profile -- whichever
        Kaggle user is signed in there is the account that gets added -- by
        launching the browser with the REAL home via $BROWSER; a sandboxed
        HOME would otherwise start an empty browser profile.
        """
        pending, env = self._new_login_sandbox()
        try:
            cmd = [config.kaggle_bin(), "auth", "login"]
            if no_browser:
                cmd.append("--no-launch-browser")
            # Inherit the terminal: the user may need to see the URL or paste a code.
            proc = subprocess.run(cmd, env=env, timeout=timeout)
            return self._save_login(pending, proc.returncode, label, make_active)
        finally:
            shutil.rmtree(pending, ignore_errors=True)

    # -- sign-in shared helpers -------------------------------------------------

    def _new_login_sandbox(self) -> tuple[Path, dict]:
        """A throwaway env dir + environment in which `kaggle auth login` saves there."""
        pending = self.envs_dir / f"pending_{uuid.uuid4().hex[:8]}"
        pending.mkdir(mode=0o700, parents=True)
        home = self._ensure_private_home(pending)
        env = os.environ.copy()
        for k in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
            env.pop(k, None)
        env["HOME"] = str(home)
        env["KAGGLE_CONFIG_DIR"] = str(pending)
        env["BROWSER"] = f"env HOME={shlex.quote(str(Path.home()))} {config.browser_opener()} %s"
        env["PYTHONUNBUFFERED"] = "1"          # so a piped URL prompt arrives at once
        return pending, env

    def _save_login(self, pending: Path, returncode: int, label: str | None,
                    make_active: bool) -> Account:
        creds = self._read_json(pending / "credentials.json")
        if returncode != 0 or not creds.get("refresh_token"):
            raise RuntimeError("Kaggle login did not complete (no credentials were saved).")
        username = (creds.get("username") or "").strip()
        if not username:
            raise RuntimeError("Login succeeded but returned no username.")
        existing = self.get_account(username)
        if existing and existing.status != "valid":
            # Signing in again repairs an invalid account in place, keeping its
            # id (and so its job history) instead of refusing it as a duplicate.
            return self._reauth_account(existing, creds, label, make_active)
        if existing:
            raise RuntimeError(
                f"'{username}' is already configured (id {existing.id}). Kaggle signed in as "
                "the account your browser is logged in to. Use 'Sign in with a link' and open "
                "the link in a private window, then sign in there as the other account."
            )
        return self.add_account(
            label=label or username,
            username=username,
            auth_type="oauth_token",
            credentials=creds,
            make_active=make_active,
            notes="Added via sandboxed `kaggle auth login`",
        )

    @_locked
    def _reauth_account(self, account: Account, creds: dict[str, Any], label: str | None,
                        make_active: bool) -> Account:
        """Replace an existing account's credentials with a fresh OAuth login."""
        doc = self.storage.load_accounts()
        target = next((a for a in doc.get("accounts", []) if a.get("id") == account.id), None)
        if target is None:
            raise RuntimeError(f"Account '{account.username}' disappeared during sign-in.")
        target["auth_type"] = "oauth_token"
        target["credentials"] = creds
        target["status"] = "valid"
        if label:
            target["label"] = label
        updated = Account.from_dict(target)

        # A stale kaggle.json from an earlier API-key setup must not shadow the new token.
        stale_key = self.envs_dir / account.id / "kaggle.json"
        if stale_key.exists():
            stale_key.unlink()
        self._sync_env_credentials(updated)

        if make_active:
            doc["active_account_id"] = updated.id
            self._update_active_symlink(updated.id)
        self.storage.save_accounts(doc)
        return updated

    # -- sign-in with a link + verification code (works from the web panel) ----
    #
    # `kaggle auth login --no-launch-browser` prints an authorize URL and reads
    # the verification code from stdin. Splitting that into start/finish lets a
    # web page show the link (open it in any browser profile or private window,
    # so any Kaggle account can be chosen) and send the code back.

    LINK_LOGIN_TTL = 15 * 60

    def start_link_login(self, label: str | None = None, make_active: bool = False,
                         wait: float = 30.0) -> dict:
        """Start a link login. Returns {"session": id, "url": authorize URL}."""
        import threading
        import time

        self._expire_link_logins()
        pending, env = self._new_login_sandbox()
        try:
            proc = subprocess.Popen(
                [config.kaggle_bin(), "auth", "login", "--no-launch-browser"], env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
        except OSError as e:
            shutil.rmtree(pending, ignore_errors=True)
            raise RuntimeError(f"Could not start the Kaggle CLI: {e}") from e

        out: list[str] = []
        found = threading.Event()

        def drain():                    # keep reading so the CLI never blocks on a full pipe
            try:
                for line in proc.stdout:
                    out.append(line)
                    if "oauth2/authorize" in line:
                        found.set()
            except (OSError, ValueError):
                pass
            finally:
                found.set()
                proc.stdout.close()

        threading.Thread(target=drain, daemon=True).start()
        found.wait(wait)
        url = next((line.strip() for line in out if "oauth2/authorize" in line), None)
        if not url:
            self._stop_proc(proc)
            shutil.rmtree(pending, ignore_errors=True)
            tail = "".join(out).strip()[-300:]
            raise RuntimeError(f"Kaggle CLI did not print a sign-in link. {tail}".strip())

        sid = uuid.uuid4().hex
        self._link_logins[sid] = dict(proc=proc, pending=pending, out=out, label=label,
                                      make_active=make_active, started=time.time())
        return {"session": sid, "url": url}

    def finish_link_login(self, session: str, code: str, timeout: int = 60) -> Account:
        """Send the verification code for a started link login and save the account."""
        sess = self._link_logins.pop(session, None)
        if not sess:
            raise RuntimeError("This sign-in has expired or was cancelled. Start again.")
        proc, pending = sess["proc"], sess["pending"]
        try:
            code = (code or "").strip()
            if not code:
                raise RuntimeError("Paste the verification code shown by Kaggle.")
            try:
                proc.stdin.write(code + "\n")
                proc.stdin.close()
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise RuntimeError("Kaggle did not accept the code in time. Start again.")
            except (BrokenPipeError, OSError):
                proc.wait(timeout=5)
            try:
                return self._save_login(pending, proc.returncode, sess["label"],
                                        sess["make_active"])
            except RuntimeError as e:
                if proc.returncode != 0:
                    tail = "".join(sess["out"]).strip().splitlines()[-1:] or [""]
                    raise RuntimeError(f"Kaggle rejected the code. {tail[0]}".strip()) from e
                raise
        finally:
            self._stop_proc(proc)
            shutil.rmtree(pending, ignore_errors=True)

    @staticmethod
    def _stop_proc(proc: subprocess.Popen) -> None:
        """Kill (if still running), reap, and close the stdin pipe of a login process."""
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover
            pass
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def cancel_link_login(self, session: str) -> bool:
        sess = self._link_logins.pop(session, None)
        if not sess:
            return False
        self._stop_proc(sess["proc"])
        shutil.rmtree(sess["pending"], ignore_errors=True)
        return True

    def _expire_link_logins(self) -> None:
        import time
        for sid, sess in list(self._link_logins.items()):
            if time.time() - sess["started"] > self.LINK_LOGIN_TTL:
                self.cancel_link_login(sid)

    def import_existing_credentials(self) -> list[Account]:
        """Import existing credentials from ~/.kaggle/credentials.json or ~/.kaggle/kaggle.json."""
        imported: list[Account] = []
        home_kaggle = Path.home() / ".kaggle"

        # 1. Check credentials.json (OAuth)
        oauth_file = home_kaggle / "credentials.json"
        if oauth_file.exists():
            try:
                with open(oauth_file, encoding="utf-8") as f:
                    data = json.load(f)
                username = data.get("username")
                if username and not self.get_account(username):
                    acc = self.add_account(
                        label=f"{username} (Default OAuth)",
                        username=username,
                        auth_type="oauth_token",
                        credentials=data,
                        notes="Auto-imported from ~/.kaggle/credentials.json",
                    )
                    imported.append(acc)
            except Exception:
                pass

        # 2. Check kaggle.json (API Key)
        api_file = home_kaggle / "kaggle.json"
        if api_file.exists():
            try:
                with open(api_file, encoding="utf-8") as f:
                    data = json.load(f)
                username = data.get("username")
                key = data.get("key")
                if username and key and not self.get_account(username):
                    acc = self.add_account(
                        label=f"{username} (Default API Key)",
                        username=username,
                        auth_type="api_key",
                        credentials={"key": key},
                        notes="Auto-imported from ~/.kaggle/kaggle.json",
                    )
                    imported.append(acc)
            except Exception:
                pass

        return imported
