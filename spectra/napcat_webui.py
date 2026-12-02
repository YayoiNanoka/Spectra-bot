"""Async HTTP client for the NapCat WebUI management API."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Callable, Mapping
from typing import Any, Self

import httpx

from spectra.config import NapCatConfig

_CREDENTIAL_TTL_SEC = 50.0 * 60.0


class NapCatWebUIError(RuntimeError):
    """Raised when a NapCat WebUI API call fails or returns an error code."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def compute_napcat_auth_hash(token: str) -> str:
    """Compute NapCat WebUI login hash ``sha256(token + '.napcat')``."""
    return hashlib.sha256(f"{token}.napcat".encode()).hexdigest()


def _is_unauthorized(status_code: int, code: Any, message: str) -> bool:
    low = message.lower()
    return status_code == 401 or any(
        kw in low for kw in ("unauthorized", "token", "credential")
    )


class NapCatWebUIClient:
    """Async client for NapCat WebUI login, QR code, and restart endpoints."""

    def __init__(
        self,
        config: NapCatConfig,
        *,
        client: httpx.AsyncClient | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._base_url = config.webui_url.strip().rstrip("/")
        self._token = config.webui_token
        self._timeout_sec = float(config.webui_timeout_sec)
        self._client = client
        self._owns_client = client is None
        self._clock = clock_fn
        self._credential = ""
        self._credential_obtained_at = 0.0
        self._credential_sig: tuple[str, str] = ("", "")
        self._auth_lock = asyncio.Lock()
        self._config_lock = asyncio.Lock()

    @property
    def config_signature(self) -> tuple[str, str, float]:
        """Return ``(normalized_url, token, timeout_sec)`` for hot-reload checks."""
        return (self._base_url, self._token, self._timeout_sec)

    def is_configured(self) -> bool:
        """Return ``True`` when a non-empty NapCat WebUI URL is configured."""
        return bool(self._base_url)

    async def _snapshot_config(self) -> tuple[str, str, float]:
        async with self._config_lock:
            return self._base_url, self._token, self._timeout_sec

    async def _ensure_client(self, timeout_sec: float) -> httpx.AsyncClient:
        async with self._config_lock:
            if self._client is None:
                self._client = httpx.AsyncClient(timeout=timeout_sec)
            return self._client

    async def update_config(self, config: NapCatConfig) -> bool:
        """Hot-update URL, token, and timeout in place under lock.

        Clears cached credentials when URL or token changes without closing
        the shared ``httpx.AsyncClient`` so in-flight requests complete cleanly.

        Returns:
            ``True`` if any effective field changed, ``False`` otherwise.
        """
        new_url = config.webui_url.strip().rstrip("/")
        new_token = config.webui_token
        new_timeout = float(config.webui_timeout_sec)
        async with self._config_lock:
            self._config = config
            url_changed = new_url != self._base_url
            token_changed = new_token != self._token
            timeout_changed = new_timeout != self._timeout_sec
            if not (url_changed or token_changed or timeout_changed):
                return False
            self._base_url = new_url
            self._token = new_token
            self._timeout_sec = new_timeout
        if url_changed or token_changed:
            async with self._auth_lock:
                self._credential = ""
                self._credential_obtained_at = 0.0
                self._credential_sig = ("", "")
        return True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the owned underlying ``httpx.AsyncClient`` if created."""
        async with self._config_lock:
            if not self._owns_client or self._client is None:
                return
            client, self._client = self._client, None
        await client.aclose()

    async def _login(
        self,
        *,
        force: bool = False,
        stale_credential: str | None = None,
    ) -> tuple[str, str, float]:
        async with self._auth_lock:
            base_url, token, timeout_sec = await self._snapshot_config()
            if not base_url:
                raise NapCatWebUIError("NapCat WebUI 管理地址未配置。")
            sig = (base_url, token)
            fresh = (
                bool(self._credential)
                and self._credential_sig == sig
                and (self._clock() - self._credential_obtained_at) < _CREDENTIAL_TTL_SEC
            )
            if stale_credential is not None:
                if fresh and self._credential != stale_credential:
                    return self._credential, base_url, timeout_sec
            elif not force and fresh:
                return self._credential, base_url, timeout_sec
            try:
                client = await self._ensure_client(timeout_sec)
                resp = await client.post(
                    f"{base_url}/api/auth/login",
                    json={"hash": compute_napcat_auth_hash(token)},
                    timeout=timeout_sec,
                )
                body = resp.json()
            except httpx.HTTPError as exc:
                raise NapCatWebUIError(
                    f"连接 NapCat WebUI 登录接口失败：{exc}"
                ) from exc
            except ValueError as exc:
                raise NapCatWebUIError(
                    f"NapCat WebUI 登录响应不是有效 JSON (HTTP {resp.status_code})",
                    status_code=resp.status_code,
                ) from exc

            if not isinstance(body, Mapping):
                raise NapCatWebUIError("NapCat WebUI 登录响应格式无效。")
            code, msg = body.get("code"), str(body.get("message") or "")
            if resp.status_code >= 400 or code != 0:
                raise NapCatWebUIError(
                    f"NapCat WebUI 登录鉴权失败：{msg or f'code={code}'}",
                    code=code if isinstance(code, int) else None,
                    status_code=resp.status_code,
                )
            data = body.get("data")
            cred = (
                str(data.get("Credential") or data.get("credential") or "")
                if isinstance(data, Mapping)
                else str(data or "")
            ).strip()
            if not cred:
                raise NapCatWebUIError("NapCat WebUI 登录成功但未返回 Credential。")
            latest_url, latest_token, _ = await self._snapshot_config()
            if (latest_url, latest_token) == sig:
                self._credential = cred
                self._credential_obtained_at = self._clock()
                self._credential_sig = sig
            return cred, base_url, timeout_sec

    async def _post_api(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        _retry_auth: bool = True,
        _stale_credential: str | None = None,
    ) -> Any:
        cred, base_url, timeout_sec = await self._login(
            stale_credential=_stale_credential
        )
        try:
            client = await self._ensure_client(timeout_sec)
            resp = await client.post(
                f"{base_url}{path}",
                json=payload if payload is not None else {},
                headers={"Authorization": f"Bearer {cred}"},
                timeout=timeout_sec,
            )
        except httpx.HTTPError as exc:
            raise NapCatWebUIError(f"请求 NapCat WebUI {path} 失败：{exc}") from exc

        try:
            body = resp.json()
        except ValueError as exc:
            if resp.status_code == 401 and _retry_auth:
                return await self._post_api(
                    path, payload, _retry_auth=False, _stale_credential=cred
                )
            raise NapCatWebUIError(
                f"NapCat WebUI {path} 响应不是有效 JSON (HTTP {resp.status_code})",
                status_code=resp.status_code,
            ) from exc

        if not isinstance(body, Mapping):
            raise NapCatWebUIError(f"NapCat WebUI {path} 响应格式无效。")
        code, msg = body.get("code"), str(body.get("message") or "")
        if _is_unauthorized(resp.status_code, code, msg):
            if _retry_auth:
                return await self._post_api(
                    path, payload, _retry_auth=False, _stale_credential=cred
                )
            raise NapCatWebUIError(
                f"NapCat WebUI 鉴权失败：{msg or 'Unauthorized'}",
                code=code if isinstance(code, int) else None,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400 or code != 0:
            raise NapCatWebUIError(
                f"NapCat WebUI {path} 调用失败：{msg or f'code={code}'}",
                code=code if isinstance(code, int) else None,
                status_code=resp.status_code,
            )
        return body.get("data")

    async def check_login_status(self) -> dict[str, Any]:
        """Query ``POST /api/QQLogin/CheckLoginStatus``."""
        raw = await self._post_api("/api/QQLogin/CheckLoginStatus")
        d = raw if isinstance(raw, Mapping) else {}
        return {
            "isLogin": bool(d.get("isLogin", False)),
            "isOffline": bool(d.get("isOffline", False)),
            "loginPhase": str(d.get("loginPhase") or ""),
            "qrLoginAccepted": bool(d.get("qrLoginAccepted", False)),
            "coreReady": bool(d.get("coreReady", False)),
            "qrcodeurl": str(d.get("qrcodeurl") or ""),
            "loginError": str(d.get("loginError") or ""),
        }

    async def get_login_info(self) -> dict[str, Any]:
        """Query ``POST /api/QQLogin/GetQQLoginInfo``."""
        raw = await self._post_api("/api/QQLogin/GetQQLoginInfo")
        d = raw if isinstance(raw, Mapping) else {}
        return {
            "uid": str(d.get("uid") or ""),
            "uin": str(d.get("uin") or ""),
            "nick": str(d.get("nick") or ""),
            "online": bool(d.get("online", False)),
            "avatarUrl": str(d.get("avatarUrl") or ""),
        }

    async def get_qrcode(self) -> str:
        """Query ``POST /api/QQLogin/GetQQLoginQrcode`` and return the QR URL."""
        raw = await self._post_api("/api/QQLogin/GetQQLoginQrcode")
        if isinstance(raw, Mapping):
            return str(raw.get("qrcode") or raw.get("qrcodeurl") or "").strip()
        return str(raw or "").strip()

    async def refresh_qrcode(self) -> dict[str, Any]:
        """Trigger ``POST /api/QQLogin/RefreshQRcode`` (fallback: ``get_qrcode``)."""
        qrcodeurl, restarting, first_err = "", False, None
        try:
            raw = await self._post_api("/api/QQLogin/RefreshQRcode")
            if isinstance(raw, Mapping):
                qrcodeurl = str(raw.get("qrcodeurl") or raw.get("qrcode") or "").strip()
                restarting = bool(raw.get("restarting", False))
            elif isinstance(raw, str):
                qrcodeurl = raw.strip()
        except NapCatWebUIError as exc:
            first_err = exc
        if not qrcodeurl and not restarting:
            try:
                qrcodeurl = await self.get_qrcode()
            except NapCatWebUIError as exc:
                raise (first_err or exc) from exc
        return {"qrcodeurl": qrcodeurl, "restarting": restarting}

    async def get_quick_login_list(self) -> list[dict[str, Any]]:
        """Query quick-login accounts with fallback to legacy endpoint."""
        try:
            raw = await self._post_api("/api/QQLogin/GetQuickLoginListNew")
        except NapCatWebUIError:
            raw = await self._post_api("/api/QQLogin/GetQuickLoginList")
        items = raw
        if isinstance(raw, Mapping):
            for key in ("list", "items", "accounts", "data"):
                if isinstance(raw.get(key), list):
                    items = raw[key]
                    break
        if not isinstance(items, list):
            return []
        out: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, Mapping):
                uin = str(item.get("uin") or item.get("qq") or "").strip()
                if uin:
                    out.append(
                        {
                            "uin": uin,
                            "nickName": str(
                                item.get("nickName") or item.get("nick") or ""
                            ).strip(),
                            "faceUrl": str(
                                item.get("faceUrl") or item.get("avatarUrl") or ""
                            ).strip(),
                            "isQuickLogin": bool(item.get("isQuickLogin", True)),
                            "isAutoLogin": bool(item.get("isAutoLogin", False)),
                        }
                    )
            elif isinstance(item, (str, int)) and str(item).strip():
                out.append(
                    {
                        "uin": str(item).strip(),
                        "nickName": "",
                        "faceUrl": "",
                        "isQuickLogin": True,
                        "isAutoLogin": False,
                    }
                )
        return out

    async def set_quick_login(self, uin: str) -> None:
        """Trigger quick login for ``uin`` via ``POST /api/QQLogin/SetQuickLogin``."""
        cleaned = str(uin).strip()
        if not cleaned:
            raise NapCatWebUIError("快速登录 QQ 号不能为空。")
        await self._post_api("/api/QQLogin/SetQuickLogin", {"uin": cleaned})

    async def get_auto_login_qq(self) -> str:
        """Query configured auto-login QQ via ``POST /api/QQLogin/GetQuickLoginQQ``."""
        raw = await self._post_api("/api/QQLogin/GetQuickLoginQQ")
        if isinstance(raw, Mapping):
            return str(raw.get("uin") or raw.get("qq") or "").strip()
        return str(raw or "").strip() if raw is not None else ""

    async def set_auto_login_qq(self, uin: str) -> None:
        """Update auto-login QQ via ``POST /api/QQLogin/SetQuickLoginQQ``."""
        await self._post_api("/api/QQLogin/SetQuickLoginQQ", {"uin": str(uin).strip()})

    async def restart_napcat(self) -> dict[str, Any]:
        """Request NapCat restart via ``POST /api/QQLogin/RestartNapCat``."""
        raw = await self._post_api("/api/QQLogin/RestartNapCat")
        return (
            dict(raw)
            if isinstance(raw, Mapping)
            else {"restarting": True, "result": raw}
        )
