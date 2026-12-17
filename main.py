import re
import unicodedata
from pathlib import Path

import joblib
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"

LANGUAGE_MODEL_PATH = MODELS_DIR / "language_model.pkl"

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"


# ============================================================
# 2. NLLB MODEL
# ============================================================

NLLB_MODEL = "facebook/nllb-200-distilled-600M"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 3. LANGUAGE CODES
# ============================================================

# Source languages supported by existing detector

LANGUAGE_CODES = {

    "English": "eng_Latn",

    "Hindi": "hin_Deva",

    "French": "fra_Latn",

    "German": "deu_Latn",

    "Spanish": "spa_Latn",

    "Spanish (South America)": "spa_Latn",

    "Portuguese (Brazil)": "por_Latn",

    "Danish": "dan_Latn",

    "Indonesian": "ind_Latn",

    "Korean": "kor_Hang",

    "Finnish": "fin_Latn",

    "Polish": "pol_Latn",

    "Turkish": "tur_Latn",

    "Malay": "zsm_Latn",

    "Swedish": "swe_Latn",

    "Latvian": "lvs_Latn",

    "Japanese": "jpn_Jpan",

    "Farsi": "pes_Arab",

    "Ukranian": "ukr_Cyrl",

    "Chinese (Simplified)": "zho_Hans",

    "Chinese (Traditional)": "zho_Hant",

    "Norwegian (Bokmal)": "nob_Latn"

}


# ============================================================
# 4. TARGET LANGUAGES
# ============================================================

# All 22 languages supported by existing detector

TARGET_LANGUAGES = {

    "Chinese (Simplified)": "zho_Hans",

    "Chinese (Traditional)": "zho_Hant",

    "Danish": "dan_Latn",

    "English": "eng_Latn",

    "Farsi": "pes_Arab",

    "Finnish": "fin_Latn",

    "French": "fra_Latn",

    "German": "deu_Latn",

    "Hindi": "hin_Deva",

    "Indonesian": "ind_Latn",

    "Japanese": "jpn_Jpan",

    "Korean": "kor_Hang",

    "Latvian": "lvs_Latn",

    "Malay": "zsm_Latn",

    "Norwegian (Bokmal)": "nob_Latn",

    "Polish": "pol_Latn",

    "Portuguese (Brazil)": "por_Latn",

    "Spanish": "spa_Latn",

    "Spanish (South America)": "spa_Latn",

    "Swedish": "swe_Latn",

    "Turkish": "tur_Latn",

    "Ukranian": "ukr_Cyrl"

}


# ============================================================
# 5. FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title="LinguaAI API",

    description="AI Powered Any-to-Any Multilingual Translator",

    version="3.0.0"

)


# ============================================================
# 6. CORS
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://localhost:5173",

        "http://127.0.0.1:5173"

    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]

)


# ============================================================
# 7. LOAD LANGUAGE DETECTION MODEL
# ============================================================

print("Loading language detection model...")


if not LANGUAGE_MODEL_PATH.exists():

    raise FileNotFoundError(

        f"Missing language model: {LANGUAGE_MODEL_PATH}"

    )


if not VECTORIZER_PATH.exists():

    raise FileNotFoundError(

        f"Missing vectorizer: {VECTORIZER_PATH}"

    )


language_model = joblib.load(

    LANGUAGE_MODEL_PATH

)


tfidf_vectorizer = joblib.load(

    VECTORIZER_PATH

)


print("Language detection model loaded.")


# ============================================================
# 8. LOAD NLLB TRANSLATION MODEL
# ============================================================

print("Loading NLLB model...")

print("Device:", DEVICE)


tokenizer = AutoTokenizer.from_pretrained(

    NLLB_MODEL

)


translation_model = AutoModelForSeq2SeqLM.from_pretrained(

    NLLB_MODEL

)


translation_model.to(DEVICE)

translation_model.eval()


print("NLLB model loaded.")


# ============================================================
# 9. REQUEST SCHEMA
# ============================================================

class TranslationRequest(BaseModel):

    text: str = Field(

        ...,

        min_length=1,

        max_length=2000

    )

    target_language: str


# ============================================================
# 10. TEXT PREPROCESSING
# ============================================================

def preprocess_text(text: str) -> str:

    text = str(text)

    # Unicode normalization

    text = unicodedata.normalize(

        "NFC",

        text

    )

    # Remove URLs

    text = re.sub(

        r"https?://\S+|www\.\S+",

        "",

        text

    )

    # Remove emails

    text = re.sub(

        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",

        "",

        text

    )

    # Remove HTML tags

    text = re.sub(

        r"<[^>]+>",

        "",

        text

    )

    # Remove extra spaces

    text = re.sub(

        r"\s+",

        " ",

        text

    )

    return text.strip()


# ============================================================
# 11. CONFIDENCE LEVEL
# ============================================================

def get_confidence_level(confidence):

    if confidence is None:

        return "Unknown"

    if confidence >= 0.80:

        return "High"

    if confidence >= 0.50:

        return "Medium"

    return "Low"


# ============================================================
# 12. LANGUAGE DETECTION
# ============================================================

def detect_language(text):

    cleaned = preprocess_text(text)

    if not cleaned:

        raise ValueError("Text is empty.")


    # TF-IDF transformation

    features = tfidf_vectorizer.transform(

        [cleaned]

    )


    # Logistic Regression prediction

    prediction = language_model.predict(

        features

    )[0]


    confidence = None


    # Prediction probability

    if hasattr(language_model, "predict_proba"):

        probabilities = language_model.predict_proba(

            features

        )[0]


        confidence = float(

            probabilities.max()

        )


    # Check source language support

    if prediction not in LANGUAGE_CODES:

        raise ValueError(

            f"Detected language is not supported: {prediction}"

        )


    return prediction, confidence


# ============================================================
# 13. ANY-TO-ANY TRANSLATION FUNCTION
# ============================================================

def translate_text(

    text,

    source_language,

    target_language

):

    # Validate source language

    if source_language not in LANGUAGE_CODES:

        raise ValueError(

            f"Unsupported source language: {source_language}"

        )


    # Validate target language

    if target_language not in TARGET_LANGUAGES:

        raise ValueError(

            f"Unsupported target language: {target_language}"

        )


    # Get source NLLB code

    source_code = LANGUAGE_CODES[

        source_language

    ]


    # Get target NLLB code

    target_code = TARGET_LANGUAGES[

        target_language

    ]


    # Same language handling

    if source_code == target_code:

        return text


    # Set source language

    tokenizer.src_lang = source_code


    # Tokenize input

    inputs = tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        max_length=512

    )


    # Move tensors to device

    inputs = {

        key: value.to(DEVICE)

        for key, value in inputs.items()

    }


    # Get target language token ID

    target_token_id = tokenizer.convert_tokens_to_ids(

        target_code

    )


    # Validate target token

    if target_token_id == tokenizer.unk_token_id:

        raise ValueError(

            f"Invalid NLLB target language code: {target_code}"

        )


    # Generate translation

    with torch.inference_mode():

        output_tokens = translation_model.generate(

            **inputs,

            forced_bos_token_id=target_token_id,

            max_length=512,

            num_beams=4,

            early_stopping=True

        )


    # Decode translated text

    result = tokenizer.batch_decode(

        output_tokens,

        skip_special_tokens=True

    )[0]


    return result.strip()


# ============================================================
# 14. ROOT API
# ============================================================

@app.get("/")

def root():

    return {

        "status": "online",

        "project": "LinguaAI",

        "version": "3.0.0",

        "message": "Any-to-Any Multilingual Translation API"

    }


# ============================================================
# 15. HEALTH API
# ============================================================

@app.get("/api/health")

def health():

    return {

        "status": "healthy",

        "language_model": "loaded",

        "translation_model": NLLB_MODEL,

        "device": DEVICE

    }


# ============================================================
# 16. AVAILABLE LANGUAGES API
# ============================================================

@app.get("/api/languages")

def get_languages():

    return {

        "languages": list(

            TARGET_LANGUAGES.keys()

        ),

        "total_languages": len(TARGET_LANGUAGES)

    }


# ============================================================
# 17. LANGUAGE DETECTION API
# ============================================================

@app.post("/api/detect")

def detect(request: TranslationRequest):

    text = preprocess_text(

        request.text

    )

    if not text:

        raise HTTPException(

            status_code=400,

            detail="Please enter valid text."

        )


    try:

        language, confidence = detect_language(

            text

        )


        level = get_confidence_level(

            confidence

        )


        warning = None


        if len(text) < 20:

            warning = (

                "Short text may reduce language detection accuracy."

            )


        return {

            "success": True,

            "detected_language": language,

            "confidence": confidence,

            "confidence_level": level,

            "warning": warning

        }


    except Exception as error:

        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# ============================================================
# 18. ANY-TO-ANY TRANSLATION API
# ============================================================

@app.post("/api/translate")

def translate(request: TranslationRequest):

    # Preprocess input

    text = preprocess_text(

        request.text

    )


    if not text:

        raise HTTPException(

            status_code=400,

            detail="Please enter some text."

        )


    # Validate target language

    if request.target_language not in TARGET_LANGUAGES:

        raise HTTPException(

            status_code=400,

            detail="Unsupported target language."

        )


    try:

        # ---------------------------------------------
        # STEP 1: AUTOMATIC SOURCE LANGUAGE DETECTION
        # ---------------------------------------------

        detected_language, confidence = detect_language(

            text

        )


        confidence_level = get_confidence_level(

            confidence

        )


        # ---------------------------------------------
        # STEP 2: WARNING
        # ---------------------------------------------

        warning = None


        if len(text) < 20:

            warning = (

                "Short text may reduce language detection accuracy."

            )


        # ---------------------------------------------
        # STEP 3: ANY-TO-ANY TRANSLATION
        # ---------------------------------------------

        translated = translate_text(

            text=text,

            source_language=detected_language,

            target_language=request.target_language

        )


        # ---------------------------------------------
        # STEP 4: RESPONSE
        # ---------------------------------------------

        return {

            "success": True,

            "input": text,

            "detected_language": detected_language,

            "confidence": confidence,

            "confidence_level": confidence_level,

            "target_language": request.target_language,

            "translation": translated,

            "warning": warning

        }


    except Exception as error:

        print("Translation error:", error)


        raise HTTPException(

            status_code=500,

            detail=str(error)

        )


# ============================================================
# 19. RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="127.0.0.1",

        port=8000,

        reload=False

    )
