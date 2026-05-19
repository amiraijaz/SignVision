"""Offline English -> Urdu lookup for the 8 supported phrases.

Used as the primary translation path so demos stay deterministic and
work without internet. Online translation (googletrans / deep-translator)
is only used as a fallback if a phrase is somehow not in the table.
"""

URDU_TABLE = {
    "Good morning":       "صبح بخیر",
    "How are you":        "آپ کیسے ہیں",
    "I am fine":          "میں ٹھیک ہوں",
    "Thank you":          "شکریہ",
    "What is your name":  "آپ کا نام کیا ہے",
    "Nice to meet you":   "آپ سے مل کر خوشی ہوئی",
    "Can you help me":    "کیا آپ میری مدد کر سکتے ہیں",
    "Listen to me":       "میری بات سنو",
}


def translate_phrase(english: str) -> str:
    """Translate a single English phrase to Urdu.

    Hits the offline table first. Falls back to deep-translator, then
    googletrans, then returns the English text unchanged.
    """
    if english in URDU_TABLE:
        return URDU_TABLE[english]

    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="en", target="ur").translate(english)
    except Exception:
        pass

    try:
        from googletrans import Translator
        return Translator().translate(english, src="en", dest="ur").text
    except Exception:
        return english


def translate_sentence(phrases: list[str]) -> str:
    """Translate a list of detected phrases, joined with Urdu commas."""
    return "، ".join(translate_phrase(p) for p in phrases)
