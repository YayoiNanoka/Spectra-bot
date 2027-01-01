"""Tests for PR #35: chatroom media rendering, episodes history, and APIs."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from spectra.config import (
    AppConfig,
    SessionConfig,
    VisionConfig,
    WebUIConfig,
    save_config,
)
from spectra.db import Database
from spectra.messages import MessageStore
from spectra.napcat import NapCatAdapter, OutboundSticker
from spectra.sessions import SessionStore
from spectra.vision import (
    ImageCaptioner,
    ImageCaptionResult,
    find_cached_media_file,
    resolve_media_cache_dir,
    save_media_cache_sync,
)
from spectra.webui import create_webui_app


def _png(
    size: tuple[int, int] = (32, 32), color: tuple[int, int, int] = (40, 120, 220)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _anim_gif() -> bytes:
    buf = io.BytesIO()
    frames = [
        Image.new("RGB", (24, 24), (255, 0, 0)),
        Image.new("RGB", (24, 24), (0, 255, 0)),
    ]
    frames[0].save(
        buf, format="GIF", save_all=True, append_images=frames[1:], duration=80, loop=0
    )
    return buf.getvalue()


async def test_messages_media_json_migration_and_roundtrip(tmp_path: Path) -> None:
    db = Database(tmp_path / "legacy.db")
    await db.connect()
    try:
        await db.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " group_id TEXT, user_id TEXT NOT NULL, sender_name TEXT NOT NULL,"
            " role TEXT NOT NULL, content TEXT NOT NULL,"
            " created_at INTEGER NOT NULL, platform_message_id TEXT,"
            " reply_to_message_id TEXT)"
        )
        await db.execute(
            "INSERT INTO _migrations (module, version) VALUES ('messages', 1)"
        )
        await db.execute(
            "INSERT INTO messages (group_id, user_id, sender_name, role,"
            " content, created_at)"
            " VALUES ('100', '10001', 'Alice', 'user', 'legacy msg', 1000)"
        )

        store = MessageStore(db)
        await store.init()
        media_payload = [
            {
                "kind": "image",
                "sha256": "a" * 64,
                "caption": "一只橘猫",
                "category": "other",
                "mime_type": "image/jpeg",
            }
        ]
        new_id = await store.append_message(
            group_id="100",
            user_id="10001",
            sender_name="Alice",
            role="user",
            content="[图片: 一只橘猫]",
            created_at=1001,
            media=media_payload,
        )

        page = await store.get_chat_messages_page(
            group_id="100", user_id=None, limit=10
        )
        assert [m["media"] for m in page["messages"]] == [[], media_payload]
        assert page["messages"][1]["id"] == new_id
        recs = await store.get_group_messages("100", limit=10)
        assert [r.media for r in recs] == [[], media_payload]
    finally:
        await db.close()


async def test_media_cache_saves_static_and_animated_and_prunes(tmp_path: Path) -> None:
    cache_dir = resolve_media_cache_dir(tmp_path / "bot.db")
    assert cache_dir == tmp_path / "media_cache"
    assert resolve_media_cache_dir(":memory:") is None

    large_png = _png((1600, 800))
    sha_static, mime_static = save_media_cache_sync(cache_dir, large_png)
    assert sha_static == hashlib.sha256(large_png).hexdigest()
    assert mime_static == "image/jpeg"
    found = find_cached_media_file(cache_dir, sha_static)
    assert found is not None
    with Image.open(found[0]) as im:
        assert max(im.size) <= 1280

    gif_bytes = _anim_gif()
    sha_gif, mime_gif = save_media_cache_sync(cache_dir, gif_bytes)
    assert mime_gif == "image/gif"
    found_gif = find_cached_media_file(cache_dir, sha_gif)
    assert found_gif is not None and found_gif[0].read_bytes() == gif_bytes

    save_media_cache_sync(cache_dir, _png((100, 100), (10, 20, 30)), max_files=2)
    assert len([p for p in cache_dir.iterdir() if p.is_file()]) == 2


async def test_napcat_inbound_media_and_outbound_text_plus_sticker_media(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        cfg = AppConfig()
        cfg.napcat.dry_run = True

        img_path = tmp_path / "cat.png"
        img_bytes = _png((40, 40))
        img_path.write_bytes(img_bytes)
        expected_sha = hashlib.sha256(img_bytes).hexdigest()

        class _FakeCaptioner(ImageCaptioner):
            async def _analyze_loaded_bytes(
                self, digest: str, raw_bytes: bytes
            ) -> ImageCaptionResult | None:
                return ImageCaptionResult(category="meme", summary="猫猫震惊")

        captioner = _FakeCaptioner(db, VisionConfig(enabled=True, api_key="k"))
        await captioner.init()
        adapter = NapCatAdapter(cfg, msg_store, captioner=captioner)

        inbound = await adapter.handle_event(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": 999,
                "group_id": 200,
                "user_id": 12345,
                "message_id": 501,
                "time": 1700000000,
                "sender": {"nickname": "Bob"},
                "message": [
                    {"type": "text", "data": {"text": "看这个"}},
                    {"type": "image", "data": {"file": img_path.as_uri()}},
                ],
            }
        )
        assert inbound is not None

        reply_id = await adapter.send_reply(
            "哈哈哈太草了",
            group_id="200",
            user_id="12345",
            self_id="999",
            stickers=[
                OutboundSticker(
                    file_uri="base64://abc", description="猫猫大笑", sticker_id=42
                )
            ],
        )
        assert reply_id is not None

        page = await msg_store.get_chat_messages_page(group_id="200", user_id=None)
        assert len(page["messages"]) == 2
        in_media = page["messages"][0]["media"]
        assert len(in_media) == 1 and in_media[0]["kind"] == "meme"
        assert (
            in_media[0]["sha256"] == expected_sha
            and in_media[0]["caption"] == "猫猫震惊"
        )
        assert page["messages"][1]["content"] == "哈哈哈太草了"
        assert page["messages"][1]["media"] == [
            {
                "kind": "sticker",
                "sticker_id": 42,
                "caption": "猫猫大笑",
                "category": "sticker",
            }
        ]
    finally:
        await db.close()


async def test_webui_media_endpoint_auth_validation_and_serving(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.db.path = str(tmp_path / "bot.db")
    save_config(cfg, cfg_path)

    cache_dir = tmp_path / "media_cache"
    sha, _ = save_media_cache_sync(cache_dir, _png((64, 64)))

    app = create_webui_app(
        WebUIConfig(auth_token="secret-token"),
        config_path=cfg_path,
        media_cache_dir=cache_dir,
    )
    client = app.test_client()
    assert (await client.get(f"/api/media/{sha}")).status_code == 401

    headers = {"Authorization": "Bearer secret-token"}
    assert (
        await client.get("/api/media/not-a-valid-sha256", headers=headers)
    ).status_code == 400
    assert (
        await client.get(f"/api/media/{'A' * 64}", headers=headers)
    ).status_code == 400
    assert (
        await client.get(f"/api/media/{'0' * 64}", headers=headers)
    ).status_code == 404

    r_ok = await client.get(f"/api/media/{sha}", headers=headers)
    assert r_ok.status_code == 200
    assert r_ok.headers["Content-Type"].startswith("image/")
    assert "private" in r_ok.headers.get("Cache-Control", "")
    assert len(await r_ok.get_data()) > 0


async def test_episodes_backfill_tracking_and_chat_messages_api(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.db.path = str(tmp_path / "bot.db")
    save_config(cfg, cfg_path)

    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        msg_store = MessageStore(db)
        await msg_store.init()
        m1 = await msg_store.append_message(
            group_id=None,
            user_id="300",
            sender_name="U1",
            role="user",
            content="旧消息1",
            created_at=1000,
        )
        m2 = await msg_store.append_message(
            group_id=None,
            user_id="300",
            sender_name="Bot",
            role="assistant",
            content="旧回复1",
            created_at=1005,
        )
        await db.execute(
            "CREATE TABLE sessions (session_key TEXT PRIMARY KEY,"
            " episode_id INTEGER NOT NULL DEFAULT 1,"
            " episode_start_id INTEGER NOT NULL DEFAULT 0,"
            " window_start_id INTEGER NOT NULL DEFAULT 0,"
            " last_message_at INTEGER NOT NULL DEFAULT 0,"
            " last_extracted_id INTEGER NOT NULL DEFAULT 0,"
            " profile_snapshot TEXT NOT NULL DEFAULT '',"
            " injected_speaker_ids_json TEXT NOT NULL DEFAULT '[]',"
            " updated_at INTEGER NOT NULL)"
        )
        await db.execute(
            "INSERT INTO _migrations (module, version) VALUES ('sessions', 2)"
        )
        await db.execute(
            "INSERT INTO sessions (session_key, episode_id, episode_start_id,"
            " window_start_id, last_message_at, last_extracted_id,"
            " profile_snapshot, updated_at)"
            " VALUES ('private:300', 1, ?, ?, 1005, 0, '', 1005)",
            (m1, m1),
        )

        session_store = SessionStore(db, msg_store, SessionConfig())
        await session_store.init()

        eps_init = await session_store.list_episodes_for_range("private:300", m1, m2)
        assert len(eps_init) == 1
        assert (
            eps_init[0]["episode_id"],
            eps_init[0]["start_msg_id"],
            eps_init[0]["end_msg_id"],
            eps_init[0]["is_active"],
        ) == (1, m1, m2, True)

        m3 = await msg_store.append_message(
            group_id=None,
            user_id="300",
            sender_name="U1",
            role="user",
            content="新话题",
            created_at=100000,
        )
        res = await session_store.resolve_episode(
            session_key="private:300",
            group_id=None,
            user_id="300",
            batch_messages=[
                SimpleNamespace(
                    db_id=m3,
                    timestamp=100000,
                    content="新话题",
                    sender_name="U1",
                    user_id="300",
                    reply_to_message_id=None,
                )
            ],
        )
        assert res.new_episode is True and res.session.episode_id == 2

        m4 = await msg_store.append_message(
            group_id=None,
            user_id="300",
            sender_name="Bot",
            role="assistant",
            content="新回复",
            created_at=100005,
        )
        await session_store.record_turn("private:300", message_at=100005, message_id=m4)

        eps = await session_store.list_episodes_for_range("private:300", m1, m4)
        assert [
            (e["episode_id"], e["start_msg_id"], e["end_msg_id"], e["is_active"])
            for e in eps
        ] == [
            (1, m1, m2, False),
            (2, m3, m4, True),
        ]
        assert eps[1]["open_reason"] == "hard_timeout"

        app = create_webui_app(
            WebUIConfig(),
            config_path=cfg_path,
            message_store=msg_store,
            session_store=session_store,
        )
        try:
            resp = await app.test_client().get("/api/chats/private:300/messages")
            assert resp.status_code == 200
            body = await resp.get_json()
            assert (
                len(body["episodes"]) == 2 and body["episodes"][1]["end_msg_id"] == m4
            )
        finally:
            await app.config["_close_owned_persona_store"]()
    finally:
        await db.close()
