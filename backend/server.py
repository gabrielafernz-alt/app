from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import re
import uuid
import base64
import logging
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field, ConfigDict

from braille_cv import recognize_braille, CVResult

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

EMERGENT_LLM_KEY = os.environ.get("EMERGENT_LLM_KEY", "")

app = FastAPI(title="BrailleEase API")
api_router = APIRouter(prefix="/api")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("brailleease")


# ---------- Models ----------
class Translation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    cv_text: str
    ai_text: Optional[str] = None
    confidence: float
    source: str  # "cv" | "ai" | "hybrid"
    notes: str = ""
    dot_count: int = 0
    cell_count: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TranslateResponse(BaseModel):
    id: str
    text: str
    cv_text: str
    ai_text: Optional[str]
    confidence: float
    source: str
    notes: str
    dot_count: int
    cell_count: int
    created_at: str


# ---------- AI Verifier ----------
PROMPT_SYSTEM = (
    "You are a strict OCR engine for Grade 1 Braille (uncontracted English Braille). "
    "Your only job is to read the dots visible in the image and output the English "
    "letters, digits, and punctuation they represent. "
    "RULES (follow exactly):\n"
    "1. Output ONLY the transcribed text. No commentary, no markdown.\n"
    "2. If you cannot clearly see a Braille cell, output a '?' for that cell.\n"
    "3. Do NOT guess words from context. Read cell by cell.\n"
    "4. Preserve spaces between words (blank cell = space).\n"
    "5. Preserve line breaks if multiple lines of Braille are visible.\n"
    "6. Only output characters you can verify from raised dots. Never invent text.\n"
    "7. If no Braille is visible at all, output the single token: NO_BRAILLE\n"
)


def _looks_plausible(text: str) -> bool:
    if not text:
        return False
    if text.strip().upper() == "NO_BRAILLE":
        return False
    # mostly ASCII letters/digits/punct/space
    clean = re.sub(r"\s+", "", text)
    if not clean:
        return False
    ok = sum(1 for c in clean if c.isalnum() or c in ".,!?;:'-\"()")
    return ok / len(clean) >= 0.7


async def _ai_verify(image_bytes: bytes, mime: str, cv_text: str) -> Optional[str]:
    """Call Gemini 3 flash via emergentintegrations to verify/correct CV reading."""
    if not EMERGENT_LLM_KEY:
        return None
    try:
        from emergentintegrations.llm.chat import LlmChat, UserMessage, FileContentWithMimeType
    except Exception as e:  # pragma: no cover
        logger.warning(f"emergentintegrations not available: {e}")
        return None

    # Write image to a temp file because FileContentWithMimeType needs a path.
    suffix = ".png" if mime == "image/png" else (".webp" if mime == "image/webp" else ".jpg")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    user_text = (
        "Transcribe the Grade 1 English Braille text visible in this image. "
        "Follow the rules in the system message strictly. Output ONLY the transcription."
    )
    if cv_text:
        user_text += (
            "\n\nFor reference only, a computer-vision pass produced this candidate "
            f"reading (which may be wrong): {cv_text!r}. "
            "Re-read the image independently and output the correct transcription. "
            "If the candidate is right, return it unchanged; otherwise correct it. "
            "Do not invent characters not visible as dots."
        )

    try:
        chat = LlmChat(
            api_key=EMERGENT_LLM_KEY,
            session_id=f"braille-{uuid.uuid4()}",
            system_message=PROMPT_SYSTEM,
        ).with_model("gemini", "gemini-3-flash-preview")
        msg = UserMessage(
            text=user_text,
            file_contents=[FileContentWithMimeType(file_path=tmp_path, mime_type=mime)],
        )
        resp = await chat.send_message(msg)
        # The library returns the assistant text string.
        text = str(resp).strip()
        # Strip code fences if any.
        text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text.strip()).strip()
        return text
    except Exception as e:
        logger.exception(f"AI verifier failed: {e}")
        return None
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def _choose_final(cv_res: CVResult, ai_text: Optional[str]) -> tuple[str, str, float]:
    """Pick final text & source label."""
    cv_text = cv_res.text
    cv_conf = cv_res.confidence

    if ai_text is not None and ai_text.strip().upper() == "NO_BRAILLE":
        # AI strongly says no braille; trust it.
        return "", "ai", 0.0

    if cv_text and cv_conf >= 0.75 and "?" not in cv_text:
        # Strong CV reading.
        if ai_text and _looks_plausible(ai_text) and ai_text.strip().lower() == cv_text.strip().lower():
            return cv_text, "hybrid", min(1.0, cv_conf + 0.1)
        return cv_text, "cv", cv_conf

    # Fall back to AI when available and plausible.
    if ai_text and _looks_plausible(ai_text):
        # if cv had partial content and ai agrees mostly, mark hybrid
        return ai_text, ("hybrid" if cv_text else "ai"), max(0.6, cv_conf)

    # If neither is great, return whichever has content.
    if cv_text:
        return cv_text, "cv", cv_conf
    if ai_text:
        return ai_text, "ai", 0.4
    return "", "cv", 0.0


# ---------- Routes ----------
@api_router.get("/")
async def root():
    return {"service": "BrailleEase", "status": "ok"}


ALLOWED_MIME = {"image/png", "image/jpeg", "image/jpg", "image/webp"}


@api_router.post("/translate", response_model=TranslateResponse)
async def translate(file: UploadFile = File(...)):
    mime = (file.content_type or "").lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in ALLOWED_MIME:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {mime}. Use PNG, JPEG or WEBP.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 12MB).")

    # 1) CV pipeline
    try:
        cv_res = recognize_braille(data)
    except Exception as e:
        logger.exception(f"CV pipeline failed: {e}")
        cv_res = CVResult(text="", confidence=0.0, dot_count=0, cell_count=0, notes=f"cv_error: {e}")

    # 2) AI verifier (always run unless CV is very high-confidence and produced text)
    ai_text: Optional[str] = None
    if not (cv_res.text and cv_res.confidence >= 0.9 and "?" not in cv_res.text):
        ai_text = await _ai_verify(data, mime, cv_res.text)

    final_text, source, conf = _choose_final(cv_res, ai_text)

    rec = Translation(
        text=final_text,
        cv_text=cv_res.text,
        ai_text=ai_text,
        confidence=round(conf, 3),
        source=source,
        notes=cv_res.notes,
        dot_count=cv_res.dot_count,
        cell_count=cv_res.cell_count,
    )
    doc = rec.model_dump()
    await db.translations.insert_one(doc)
    return TranslateResponse(**doc)


@api_router.get("/translations", response_model=List[TranslateResponse])
async def list_translations(limit: int = 20):
    limit = max(1, min(100, limit))
    cursor = db.translations.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    items = await cursor.to_list(limit)
    return items


@api_router.delete("/translations")
async def clear_translations():
    result = await db.translations.delete_many({})
    return {"deleted": result.deleted_count}


app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
