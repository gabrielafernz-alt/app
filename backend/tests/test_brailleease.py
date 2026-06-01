"""BrailleEase backend API tests."""
import io
import os
import pytest
import requests
from PIL import Image, ImageDraw

BASE_URL = os.environ.get("REACT_APP_BACKEND_URL", "").rstrip("/") or "http://localhost:8001"
# Fall back to local if REACT_APP_BACKEND_URL is frontend env; backend tests run via /api.

WORD = [
    {1, 2, 5}, {1, 5}, {1, 2, 3}, {1, 2, 3}, {1, 3, 5}  # h e l l o
]
DOT_R, DX, DY, CELL_W, PAD = 8, 24, 24, 70, 40


def _make_hello_png_bytes():
    w = PAD * 2 + CELL_W * len(WORD)
    h = PAD * 2 + DY * 2 + DOT_R * 2 + 20
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    for ci, cell in enumerate(WORD):
        ox = PAD + ci * CELL_W
        oy = PAD
        for did in cell:
            col = 0 if did in (1, 2, 3) else 1
            row = {1: 0, 2: 1, 3: 2, 4: 0, 5: 1, 6: 2}[did]
            x = ox + col * DX
            y = oy + row * DY
            d.ellipse((x - DOT_R, y - DOT_R, x + DOT_R, y + DOT_R), fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_hello_jpeg_bytes():
    png = _make_hello_png_bytes()
    img = Image.open(io.BytesIO(png)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_blank_png_bytes():
    img = Image.new("RGB", (400, 200), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module", autouse=True)
def clear_history_before():
    # Clear once
    requests.delete(f"{BASE_URL}/api/translations", timeout=15)
    yield


def test_root():
    r = requests.get(f"{BASE_URL}/api/", timeout=15)
    assert r.status_code == 200
    data = r.json()
    assert data.get("service") == "BrailleEase"
    assert data.get("status") == "ok"


def test_translate_png_hello():
    data = _make_hello_png_bytes()
    r = requests.post(
        f"{BASE_URL}/api/translate",
        files={"file": ("hello.png", data, "image/png")},
        timeout=90,
    )
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["text"].strip().lower() == "hello", j
    assert j["confidence"] > 0.7, j
    assert j["source"] in ("cv", "hybrid", "ai")
    assert "id" in j


def test_translate_jpeg_hello():
    data = _make_hello_jpeg_bytes()
    r = requests.post(
        f"{BASE_URL}/api/translate",
        files={"file": ("hello.jpg", data, "image/jpeg")},
        timeout=90,
    )
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["text"].strip().lower() == "hello", j
    assert j["confidence"] > 0.7


def test_translate_unsupported_mime():
    r = requests.post(
        f"{BASE_URL}/api/translate",
        files={"file": ("x.gif", b"GIF89a\x00\x00", "image/gif")},
        timeout=30,
    )
    assert r.status_code == 400


def test_translate_empty_body():
    # FastAPI requires the file part; sending no file -> 422. Sending empty bytes -> 400.
    r = requests.post(
        f"{BASE_URL}/api/translate",
        files={"file": ("empty.png", b"", "image/png")},
        timeout=30,
    )
    assert r.status_code == 400


def test_translate_blank_no_hallucination():
    data = _make_blank_png_bytes()
    r = requests.post(
        f"{BASE_URL}/api/translate",
        files={"file": ("blank.png", data, "image/png")},
        timeout=90,
    )
    assert r.status_code == 200, r.text
    j = r.json()
    # System must not hallucinate. Either empty text, or AI source with low/zero confidence.
    txt = (j.get("text") or "").strip()
    assert txt == "" or j["confidence"] < 0.5, j


def test_list_translations():
    r = requests.get(f"{BASE_URL}/api/translations", timeout=15)
    assert r.status_code == 200
    items = r.json()
    assert isinstance(items, list)
    assert len(items) >= 2  # at least our hello PNG & JPEG inserted
    # sorted desc
    if len(items) >= 2:
        assert items[0]["created_at"] >= items[-1]["created_at"]


def test_delete_translations():
    r = requests.delete(f"{BASE_URL}/api/translations", timeout=15)
    assert r.status_code == 200
    j = r.json()
    assert "deleted" in j
    # verify empty now
    r2 = requests.get(f"{BASE_URL}/api/translations", timeout=15)
    assert r2.status_code == 200
    assert r2.json() == []
