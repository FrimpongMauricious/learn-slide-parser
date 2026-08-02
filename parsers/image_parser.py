"""Extracts text from a single image using pytesseract (Tesseract OCR)."""
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from PIL import Image


def parse_image(file_path: str) -> list[dict]:
    """Return a single-item list of {slide_number, text} for the whole image."""
    image = Image.open(file_path)
    text = pytesseract.image_to_string(image)
    return [{"slide_number": 1, "text": text.strip()}]
