"""
Proactive checks run by the background worker (`kfleet worker` / `kfleet serve`):

* **Sign-in watchdog.** Every `auth_check_hours` each account is probed with a
  cheap read-only call (`kaggle kernels list --mine --page-size 1`). When
  Kaggle rejects the credentials, the account is marked `invalid` (so
  `--account auto` and the queue stop picking it) and a `TOKEN_INVALID`
  notification is sent once, before a queued run fails on it. Network errors
  and rate limits say nothing about the sign-in, so they never change the
  account's status.
* **Quota digest.** `digest_hours_before_reset` hours before the weekly quota
  reset, one `QUOTA_DIGEST` notification lists actual GPU quota readings from
  Kaggle for each account. Stale and unavailable readings are identified and
  are never replaced with fleet estimates.

Settings and the last results live in `<state dir>/watchdog.json` (mode 0600).
It holds no credentials.
"""

from __future__ import annotations

from datetime import datetime, timedelta, UTC
import math
from typing import TYPE_CHECKING, Any

from .auth_probe import classify_auth_probe
from .kaggle_runner import quota_info
from .models import QueueState, utc_now_iso

if TYPE_CHECKING:
    from .kaggle_runner import KaggleRunner

WATCHDOG_FILE = "watchdog.json"
DEFAULT_SETTINGS = {"auth_check_hours": 6.0, "digest_hours_before_reset": 24.0}
MIN_AUTH_CHECK_HOURS = 0.25

def _parse(ts: Any) -> datetime | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def classify_probe(returncode: int, output: str) -> str:
    """'valid', 'invalid' (Kaggle rejected the sign-in) or 'unknown' (couldn't tell)."""
    return classify_auth_probe(returncode, output)


class OpsWatchdog:
    """Sign-in watchdog and quota digest. `tick()` is cheap when nothing is due."""

    def __init__(self, runner: KaggleRunner) -> None:
        self.runner = runner
        self.storage = runner.storage
        self.path = self.storage.base_dir / WATCHDOG_FILE

    # -- state -----------------------------------------------------------------

    def _load(self) -> dict[str, Any]:
        doc = self.storage._safe_read(self.path, dict)
        if not isinstance(doc, dict):
            doc = {}
        doc.setdefault("settings", {})
        doc.setdefault("accounts", {})
        doc.setdefault("digest", {})
        return doc

    def _save(self, doc: dict[str, Any]) -> None:
        self.storage._atomic_write(self.path, doc, mode=0o600)

    def settings(self) -> dict[str, float]:
        stored = self._load()["settings"]
        out = dict(DEFAULT_SETTINGS)
        for key in DEFAULT_SETTINGS:
            try:
                if key in stored:
                    out[key] = max(0.0, float(stored[key]))
            except (TypeError, ValueError):
                pass
        return out

    def configure(self, auth_check_hours: float | None = None,
                  digest_hours_before_reset: float | None = None) -> dict[str, float]:
        """Change settings; 0 turns a check off."""
        with self.storage.transaction():
            doc = self._load()
            if auth_check_hours is not None:
                v = float(auth_check_hours)
                if v < 0 or (0 < v < MIN_AUTH_CHECK_HOURS):
                    raise ValueError(f"auth check interval must be 0 (off) or at least "
                                     f"{MIN_AUTH_CHECK_HOURS} hours")
                doc["settings"]["auth_check_hours"] = v
            if digest_hours_before_reset is not None:
                v = float(digest_hours_before_reset)
                if not 0 <= v <= 167:
                    raise ValueError("digest lead time must be between 0 (off) and 167 hours")
                doc["settings"]["digest_hours_before_reset"] = v
            self._save(doc)
        return self.settings()

    # -- sign-in watchdog ------------------------------------------------------

    def probe(self, account: Any) -> tuple[str, str]:
        """(state, message) for one account. One read-only Kaggle call; never raises."""
        try:
            proc = self.runner.account_manager.run_kaggle(
                account, ["kernels", "list", "--mine", "--page-size", "1"], timeout=30)
        except Exception as e:
            return "unknown", f"probe failed: {e}"
        out = (proc.stderr or proc.stdout or "").strip()
        state = classify_probe(proc.returncode, out)
        if state == "valid":
            return state, "sign-in works"
        last = out.splitlines()[-1][:300] if out else f"exit code {proc.returncode}"
        return state, last

    def _pending_items_for(self, account: Any) -> int:
        try:
            items = self.storage.load_queue().get("items", [])
        except Exception:
            return 0
        return sum(1 for i in items if i.get("state") == QueueState.PENDING
                   and (i.get("options") or {}).get("account_id") in (account.id, account.username))

    def check_accounts(self, now: datetime | None = None, force: bool = False,
                       only: str | None = None) -> list[dict[str, Any]]:
        """
        Probe every account that is due (all of them with `force`, or just
        `only`). Returns one result per probed account.
        """
        now = now or datetime.now(UTC)
        every = self.settings()["auth_check_hours"]
        if not force and every <= 0:
            return []
        mgr = self.runner.account_manager
        accounts = mgr.list_accounts()
        if only:
            acc = mgr.get_account(only)
            if acc is None:
                raise ValueError(f"Account '{only}' not found.")
            accounts = [acc]

        state_doc = self._load()["accounts"]
        results = []
        for acc in accounts:
            prev = state_doc.get(acc.id) or {}
            marked_by_us = bool(prev.get("marked_invalid"))
            last = _parse(prev.get("last_checked_at"))
            if not force and last and now - last < timedelta(hours=every):
                continue
            state, message = self.probe(acc)
            result = {"account_id": acc.id, "username": acc.username, "result": state,
                      "message": message, "previous_status": acc.status, "status": acc.status,
                      "alerted": False}
            if state == "invalid" and acc.status != "invalid":
                mgr.update_account(acc.id, status="invalid")
                result["status"] = "invalid"
                result["alerted"] = self._alert_invalid(acc, message)
                marked_by_us = True
            elif state == "valid" and acc.status == "invalid" and marked_by_us:
                # Only undo an `invalid` this watchdog set. The probe can't see an
                # identity mismatch (credentials leaking from another account),
                # which `kfleet account test` marks invalid; that must stick.
                mgr.update_account(acc.id, status="valid")
                result["status"] = "valid"
                marked_by_us = False
            elif state == "valid" and acc.status == "invalid":
                result["message"] = ("sign-in works, but the account was marked invalid by an account "
                                     "test; run `kfleet account test` to re-check it")
            results.append(result)
            with self.storage.transaction():
                doc = self._load()
                doc["accounts"][acc.id] = {"username": acc.username, "last_checked_at": now.isoformat(),
                                           "result": state, "message": result["message"][:300],
                                           "marked_invalid": marked_by_us}
                self._save(doc)
        return results

    def _alert_invalid(self, account: Any, message: str) -> bool:
        notifier = self.runner.notifier
        if not notifier:
            return False
        pending = self._pending_items_for(account)
        text = (f"The Kaggle sign-in for @{account.username} stopped working ({message}). "
                f"KaggleFleet will not push runs to it until it is fixed. "
                f"Sign in again with `kfleet account login` (or replace its API key), then "
                f"`kfleet account test {account.username}`.")
        if pending:
            text += f" {pending} queued run(s) are waiting for this account."
        try:
            from .notifications import NotificationEvent
            notifier.send(NotificationEvent(event_type="TOKEN_INVALID", message=text,
                                            username=account.username))
            return True
        except Exception:
            return False

    # -- quota digest ----------------------------------------------------------

    def build_digest(self, now: datetime | None = None) -> dict[str, Any]:
        """Build a quota digest from per-account Kaggle readings, never fleet estimates."""
        now = now or datetime.now(UTC)
        quota = quota_info(now)
        accounts = self.runner.account_manager.list_accounts()

        # Active-job counts are optional operational context only. They are not
        # used to calculate GPU hours or remaining quota.
        try:
            fleet_usage = self.runner.gpu_usage_by_account(now)
        except Exception:
            fleet_usage = {}

        rows: list[dict[str, Any]] = []
        for account in accounts:
            try:
                snapshot = self.runner.account_manager.get_actual_quota(account.id)
            except Exception as exc:
                snapshot = {
                    "source": "kaggle",
                    "status": "unavailable",
                    "fetched_at": None,
                    "resources": {},
                    "error": f"Quota lookup failed ({type(exc).__name__}).",
                }

            if not isinstance(snapshot, dict):
                snapshot = {
                    "status": "unavailable",
                    "fetched_at": None,
                    "resources": {},
                    "error": "Kaggle returned an invalid quota response.",
                }
            resources = snapshot.get("resources")
            gpu = resources.get("GPU") if isinstance(resources, dict) else None
            values: dict[str, float | None] = {
                "gpu_hours": None,
                "gpu_hours_left": None,
                "gpu_quota_hours": None,
            }
            if isinstance(gpu, dict):
                raw_values = {
                    "gpu_hours": gpu.get("used_hours"),
                    "gpu_hours_left": gpu.get("remaining_hours"),
                    "gpu_quota_hours": gpu.get("total_hours"),
                }
                parsed: dict[str, float] = {}
                for key, value in raw_values.items():
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        break
                    number = float(value)
                    if not math.isfinite(number) or number < 0:
                        break
                    parsed[key] = number
                if len(parsed) == len(raw_values):
                    values = parsed

            status = str(snapshot.get("status") or "unavailable").lower()
            if values["gpu_hours"] is None:
                status = "unavailable"

            usage = fleet_usage.get(account.id, {})
            active_jobs = usage.get("active_jobs", 0)
            if isinstance(active_jobs, bool) or not isinstance(active_jobs, int) or active_jobs < 0:
                active_jobs = 0

            rows.append({
                "account_id": account.id,
                "username": account.username,
                **values,
                "active_jobs": active_jobs,
                "quota_status": status,
                "quota_fetched_at": snapshot.get("fetched_at"),
                "quota_error": snapshot.get("error"),
            })

        available = [row for row in rows if row["gpu_hours"] is not None]
        complete = bool(rows) and len(available) == len(rows)
        used_total = round(sum(row["gpu_hours"] for row in available), 1)
        left_total = round(sum(row["gpu_hours_left"] for row in available), 1)
        quota_total = round(sum(row["gpu_quota_hours"] for row in available), 1)

        secs = quota["quota_resets_in_seconds"]
        reset = quota["quota_reset_at"][:16].replace("T", " ")
        prefix = (
            f"Kaggle GPU quota resets in {secs // 3600}h {secs % 3600 // 60:02d}m "
            f"({reset} UTC). "
        )
        if complete:
            lines = [
                prefix + f"Actual Kaggle quota: {used_total:.1f} h used, "
                f"{left_total:.1f} h remaining of {quota_total:.1f} h "
                f"across {len(rows)} account(s)."
            ]
        elif available:
            lines = [
                prefix + f"Partial actual Kaggle quota: {used_total:.1f} h used, "
                f"{left_total:.1f} h remaining of {quota_total:.1f} h "
                f"for {len(available)}/{len(rows)} account(s). "
                "Other account quota readings are unavailable; totals are incomplete."
            ]
        else:
            lines = [
                prefix + "Actual Kaggle GPU quota is unavailable for all "
                f"{len(rows)} account(s); no fleet estimate was substituted."
            ]

        def sort_key(row: dict[str, Any]) -> tuple[bool, float, str]:
            left = row["gpu_hours_left"]
            return (left is None, -(left or 0.0), row["username"].casefold())

        for row in sorted(rows, key=sort_key):
            if row["gpu_hours"] is None:
                detail = f"quota unavailable ({row['quota_status']})"
            else:
                detail = (
                    f"{row['gpu_hours_left']:.1f} h left "
                    f"({row['gpu_hours']:.1f} used / {row['gpu_quota_hours']:.1f} total)"
                )
                if row["quota_status"] == "stale":
                    detail += "; stale Kaggle snapshot"
                elif row["quota_status"] != "fresh":
                    detail += f"; source status: {row['quota_status']}"
            busy = (
                f", {row['active_jobs']} KaggleFleet-tracked active job(s)"
                if row["active_jobs"] else ""
            )
            flag = " (sign-in invalid)" if self._status_of(row["account_id"]) == "invalid" else ""
            lines.append(f"  @{row['username']}: {detail}{busy}{flag}")

        if not rows:
            lines.append("No Kaggle accounts are configured.")
        elif not complete:
            lines.append("Totals include only accounts with an available Kaggle GPU quota reading.")

        return {
            "quota_window_start": quota["quota_window_start"],
            "quota_reset_at": quota["quota_reset_at"],
            "gpu_hours": used_total if available else None,
            "gpu_hours_left": left_total if available else None,
            "gpu_quota_hours": quota_total if available else None,
            "actual_quota_complete": complete,
            "available_accounts": len(available),
            "total_accounts": len(rows),
            "accounts": rows,
            "message": "\n".join(lines),
        }

    def _status_of(self, account_id: str) -> str | None:
        acc = self.runner.account_manager.get_account(account_id)
        return acc.status if acc else None

    def digest_due(self, now: datetime | None = None) -> bool:
        now = now or datetime.now(UTC)
        hours = self.settings()["digest_hours_before_reset"]
        if hours <= 0:
            return False
        q = quota_info(now)
        reset = _parse(q["quota_reset_at"])
        if reset is None or now < reset - timedelta(hours=hours):
            return False
        return self._load()["digest"].get("last_window") != q["quota_window_start"]

    def send_digest(self, now: datetime | None = None, force: bool = False) -> dict[str, Any]:
        """Send the digest if it is due (or `force`). Returns what happened."""
        now = now or datetime.now(UTC)
        if not force and not self.digest_due(now):
            return {"sent": False, "reason": "not due"}
        notifier = self.runner.notifier
        if not notifier:
            return {"sent": False, "reason": "no notification channel configured"}
        digest = self.build_digest(now)
        from .notifications import NotificationEvent
        try:
            results = notifier.send(NotificationEvent(event_type="QUOTA_DIGEST",
                                                      message=digest["message"]), force=force)
        except Exception as e:
            results = [{"channel": "?", "ok": False, "error": str(e)}]
        with self.storage.transaction():
            doc = self._load()
            # Marked even when a channel failed, so a broken webhook is not retried every tick.
            doc["digest"] = {"last_window": digest["quota_window_start"], "sent_at": utc_now_iso()}
            self._save(doc)
        return {"sent": True, "results": results if isinstance(results, list) else [], **digest}

    # -- worker hook / status ----------------------------------------------------

    def tick(self, now: datetime | None = None) -> dict[str, Any]:
        """Called by the worker every tick. Does nothing until a check is due."""
        now = now or datetime.now(UTC)
        out: dict[str, Any] = {"auth_checks": self.check_accounts(now)}
        if self.digest_due(now):
            out["digest"] = self.send_digest(now)
        return out

    def status(self, now: datetime | None = None) -> dict[str, Any]:
        """Settings, last results and next due times. Safe for `--json` and `/api/*`."""
        now = now or datetime.now(UTC)
        doc = self._load()
        settings = self.settings()
        every = settings["auth_check_hours"]
        accounts = []
        for acc in self.runner.account_manager.list_accounts():
            st = doc["accounts"].get(acc.id) or {}
            last = _parse(st.get("last_checked_at"))
            nxt = None
            if every > 0:
                nxt = (last + timedelta(hours=every)).isoformat() if last else now.isoformat()
            accounts.append({"account_id": acc.id, "username": acc.username, "status": acc.status,
                             "last_checked_at": st.get("last_checked_at"),
                             "last_result": st.get("result"), "last_message": st.get("message"),
                             "next_check_at": nxt})
        q = quota_info(now)
        hours = settings["digest_hours_before_reset"]
        reset = _parse(q["quota_reset_at"])
        sent_this_week = doc["digest"].get("last_window") == q["quota_window_start"]
        next_digest = None
        if hours > 0 and reset is not None:
            at = reset - timedelta(hours=hours)
            if sent_this_week:
                at += timedelta(days=7)
            next_digest = max(at, now).isoformat()
        return {"settings": settings, "accounts": accounts,
                "digest": {"last_sent_at": doc["digest"].get("sent_at"),
                           "sent_this_week": sent_this_week, "next_digest_at": next_digest,
                           "quota_reset_at": q["quota_reset_at"]},
                "notifications_configured": bool(self.runner.notifier),
                "state_file": str(self.path)}
