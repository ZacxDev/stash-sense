"""Tests for POST /identify/file (arbitrary-media face identification).

These tests exercise the additive file-upload endpoint without any ML/GPU deps:
the heavy pipeline functions (run_image_pipeline / run_video_pipeline), ffmpeg,
and the recognizer are mocked. They assert the response contract, the error
codes (400/413/415), the video frame-sampling path, and -- crucially -- that the
CPU-heavy work is offloaded off the event loop so /health stays responsive
(mirroring the k8s liveness-probe requirement).
"""

import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import identification_router as ir
import database_health_router as dh_mod
import file_identification as fi


# ==================== Fixtures ====================


def _png_bytes(size=(64, 64), color=(120, 80, 60)) -> bytes:
    """A small, real PNG so the load_image_from_path decode path runs for real."""
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client():
    """App with the identification + health routers and a loaded recognizer.

    The DB-availability dependency is overridden to a no-op so tests focus on the
    endpoint logic rather than ResourceManager wiring.
    """
    original_recognizer = ir._recognizer
    original_dh_recognizer = dh_mod._recognizer

    ir._recognizer = Mock()  # non-None => "database loaded"
    dh_mod._recognizer = Mock()
    dh_mod._recognizer.performers = {f"p{i}": Mock() for i in range(3)}
    dh_mod._recognizer.faces = {f"f{i}": Mock() for i in range(5)}
    dh_mod._multi_signal_matcher = None
    dh_mod._db_manifest = {"version": "test"}
    dh_mod._db_updater = None

    app = FastAPI()
    app.include_router(ir.router)
    app.include_router(dh_mod.router)
    app.dependency_overrides[ir.require_db_available] = lambda: None

    yield TestClient(app)

    app.dependency_overrides.clear()
    ir._recognizer = original_recognizer
    dh_mod._recognizer = original_dh_recognizer


# ==================== Unit tests: helpers ====================


class TestMediaTypeInference:
    def test_content_type_wins(self):
        assert fi.infer_media_type("video/mp4", "x.jpg") == "video"
        assert fi.infer_media_type("image/png", "x.mkv") == "image"

    def test_extension_fallback(self):
        assert fi.infer_media_type(None, "clip.WEBM") == "video"
        assert fi.infer_media_type("application/octet-stream", "pic.WEBP") == "image"

    def test_unknown_returns_none(self):
        assert fi.infer_media_type(None, "blob.bin") is None
        assert fi.infer_media_type(None, "noext") is None
        assert fi.infer_media_type(None, None) is None


class TestPersonDedup:
    def test_dedup_keeps_highest_confidence_sorted(self):
        pairs = [
            ("a", "Alice", 0.7),
            ("b", "Bob", 0.9),
            ("a", "Alice", 0.85),  # higher conf for a -> should win
            (None, "Ignored", 0.99),  # no id -> dropped
        ]
        out = fi._person_dicts_from_matches(pairs)
        assert [p["performer_id"] for p in out] == ["b", "a"]  # sorted desc conf
        a = next(p for p in out if p["performer_id"] == "a")
        assert a["confidence"] == 0.85
        assert a["name"] == "Alice"

    def test_empty(self):
        assert fi._person_dicts_from_matches([]) == []


# ==================== Image path ====================


class TestImagePath:
    def test_image_returns_persons_shape(self, client, monkeypatch):
        monkeypatch.setattr(
            ir, "run_image_pipeline",
            lambda *a, **k: (2, [
                {"performer_id": "uuid-1", "name": "Jane Doe", "confidence": 0.91},
            ]),
        )
        resp = client.post(
            "/identify/file",
            files={"file": ("shot.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["media_type"] == "image"
        assert data["faces_detected"] == 2
        assert data["persons"] == [
            {"performer_id": "uuid-1", "name": "Jane Doe", "confidence": 0.91}
        ]

    def test_image_no_face_is_empty_persons_200(self, client, monkeypatch):
        monkeypatch.setattr(ir, "run_image_pipeline", lambda *a, **k: (0, []))
        resp = client.post(
            "/identify/file",
            files={"file": ("blank.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["persons"] == []
        assert data["faces_detected"] == 0
        assert data["media_type"] == "image"

    def test_pipeline_failure_returns_500(self, client, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("detector exploded")

        monkeypatch.setattr(ir, "run_image_pipeline", boom)
        resp = client.post(
            "/identify/file",
            files={"file": ("shot.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 500
        assert "Face identification failed" in resp.json()["detail"]

    def test_image_media_type_override_on_generic_content_type(self, client, monkeypatch):
        """A real PNG sent as octet-stream + media_type=image still decodes."""
        monkeypatch.setattr(ir, "run_image_pipeline", lambda *a, **k: (1, []))
        resp = client.post(
            "/identify/file",
            files={"file": ("x.dat", _png_bytes(), "application/octet-stream")},
            data={"media_type": "image"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["media_type"] == "image"


# ==================== Video path ====================


class TestVideoPath:
    def _patch_video(self, monkeypatch, frames=None, pipeline_ret=(5, None)):
        frames = frames if frames is not None else [Mock(), Mock(), Mock()]
        monkeypatch.setattr(ir, "check_ffmpeg_available", lambda *a, **k: True)
        monkeypatch.setattr(ir, "probe_duration_sec", lambda *a, **k: 120.0)
        extract_mock = AsyncMock(
            return_value=SimpleNamespace(frames=frames, errors=[])
        )
        monkeypatch.setattr(ir, "extract_frames", extract_mock)
        n_faces, persons = pipeline_ret
        if persons is None:
            persons = [{"performer_id": "vid-1", "name": "Ada", "confidence": 0.77}]
        monkeypatch.setattr(
            ir, "run_video_pipeline", lambda *a, **k: (n_faces, persons)
        )
        return extract_mock

    def test_video_frame_sampling_returns_persons(self, client, monkeypatch):
        self._patch_video(monkeypatch)
        resp = client.post(
            "/identify/file",
            files={"file": ("clip.mp4", b"\x00\x00fake-mp4", "video/mp4")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["media_type"] == "video"
        assert data["faces_detected"] == 5
        assert data["persons"][0]["performer_id"] == "vid-1"

    def test_video_num_frames_override_flows_to_extraction(self, client, monkeypatch):
        extract_mock = self._patch_video(monkeypatch)
        resp = client.post(
            "/identify/file",
            files={"file": ("clip.mp4", b"fake", "video/mp4")},
            data={"num_frames": "17"},
        )
        assert resp.status_code == 200, resp.text
        # extract_frames(temp_path, duration, api_key=..., config=...)
        _, kwargs = extract_mock.call_args
        config = kwargs["config"]
        assert config.num_frames == 17

    def test_video_default_num_frames(self, client, monkeypatch):
        extract_mock = self._patch_video(monkeypatch)
        resp = client.post(
            "/identify/file",
            files={"file": ("clip.mov", b"fake", "video/quicktime")},
        )
        assert resp.status_code == 200, resp.text
        _, kwargs = extract_mock.call_args
        # Falls back to face_config.NUM_FRAMES (no settings module in CI).
        assert kwargs["config"].num_frames == ir.face_config.NUM_FRAMES

    def test_video_undecodable_returns_415(self, client, monkeypatch):
        monkeypatch.setattr(ir, "check_ffmpeg_available", lambda *a, **k: True)
        monkeypatch.setattr(ir, "probe_duration_sec", lambda *a, **k: None)
        resp = client.post(
            "/identify/file",
            files={"file": ("broken.mp4", b"not-a-video", "video/mp4")},
        )
        assert resp.status_code == 415

    def test_video_no_frames_extracted_is_empty_200(self, client, monkeypatch):
        self._patch_video(monkeypatch, frames=[], pipeline_ret=(0, []))
        resp = client.post(
            "/identify/file",
            files={"file": ("clip.mp4", b"fake", "video/mp4")},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["persons"] == []
        assert resp.json()["faces_detected"] == 0


# ==================== Errors: 400 / 413 / 415 ====================


class TestErrorHandling:
    def test_missing_file_returns_400(self, client):
        resp = client.post("/identify/file")
        assert resp.status_code == 400
        assert "file" in resp.json()["detail"].lower()

    def test_empty_file_returns_400(self, client):
        resp = client.post(
            "/identify/file",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert resp.status_code == 400

    def test_explicit_bad_media_type_returns_415(self, client):
        resp = client.post(
            "/identify/file",
            files={"file": ("a.bin", b"data", "application/octet-stream")},
            data={"media_type": "audio"},
        )
        assert resp.status_code == 415

    def test_inferred_unsupported_type_returns_415(self, client, monkeypatch):
        # No content-type/extension hint, probe says not-video, decode fails.
        monkeypatch.setattr(ir, "probe_is_video", lambda *a, **k: False)
        resp = client.post(
            "/identify/file",
            files={"file": ("blob", b"\x01\x02\x03\x04notmedia", "application/octet-stream")},
        )
        assert resp.status_code == 415

    def test_oversized_returns_413(self, client, monkeypatch):
        monkeypatch.setattr(ir, "MAX_UPLOAD_BYTES", 8)  # tiny cap
        resp = client.post(
            "/identify/file",
            files={"file": ("big.png", b"x" * 4096, "image/png")},
        )
        assert resp.status_code == 413
        assert "size" in resp.json()["detail"].lower()


# ==================== Non-blocking / liveness ====================


class TestNonBlocking:
    def test_pipeline_runs_in_worker_thread(self, client, monkeypatch):
        """The CPU-heavy pipeline must run off the main/event-loop thread.

        Proves the endpoint offloads detection via asyncio.to_thread, which is
        what keeps /health responsive under load.
        """
        recorded = {}

        def record_thread(*a, **k):
            recorded["thread"] = threading.current_thread()
            recorded["is_main"] = threading.current_thread() is threading.main_thread()
            return (1, [])

        monkeypatch.setattr(ir, "run_image_pipeline", record_thread)
        resp = client.post(
            "/identify/file",
            files={"file": ("shot.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        assert recorded["is_main"] is False

    @pytest.mark.asyncio
    async def test_health_stays_responsive_during_scan(self, monkeypatch):
        """/health returns promptly while a slow /identify/file scan is running.

        Runs the app over ASGI with a genuinely concurrent client. The scan's
        pipeline blocks for 0.4s inside a threadpool; /health must not wait for
        it (the whole point of the to_thread offload vs the old blocked-loop /
        SIGKILL problem).
        """
        import httpx

        original_ir = ir._recognizer
        original_dh = dh_mod._recognizer
        ir._recognizer = Mock()
        dh_mod._recognizer = Mock()
        dh_mod._recognizer.performers = {"p": Mock()}
        dh_mod._recognizer.faces = {"f": Mock()}
        dh_mod._multi_signal_matcher = None
        dh_mod._db_manifest = {"version": "test"}
        dh_mod._db_updater = None

        def slow_pipeline(*a, **k):
            time.sleep(0.4)  # blocking CPU work -- must be in a worker thread
            return (1, [{"performer_id": "x", "name": "X", "confidence": 0.5}])

        monkeypatch.setattr(ir, "run_image_pipeline", slow_pipeline)

        app = FastAPI()
        app.include_router(ir.router)
        app.include_router(dh_mod.router)
        app.dependency_overrides[ir.require_db_available] = lambda: None

        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as ac:
                scan = ac.post(
                    "/identify/file",
                    files={"file": ("shot.png", _png_bytes(), "image/png")},
                )
                # Kick off the scan, then time a /health call while it runs.
                import asyncio
                scan_task = asyncio.ensure_future(scan)
                await asyncio.sleep(0.05)  # let the scan enter the threadpool

                t0 = time.monotonic()
                health = await ac.get("/health")
                health_latency = time.monotonic() - t0

                scan_resp = await scan_task

            assert health.status_code == 200
            assert scan_resp.status_code == 200
            # /health must return well before the 0.4s scan would if it blocked.
            assert health_latency < 0.3, f"/health blocked for {health_latency:.3f}s"
        finally:
            app.dependency_overrides.clear()
            ir._recognizer = original_ir
            dh_mod._recognizer = original_dh
