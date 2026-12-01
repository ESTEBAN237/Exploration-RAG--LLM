"""
OCR avec GOT OCR 2.0 (modèle Hugging Face).

Le modèle est configuré ici pour tourner sur GPU (device_map="cuda"),
je l'ai donc testé sur Google Colab et pas sur mon PC.
"""

import sys
from pathlib import Path

from transformers import AutoModel, AutoTokenizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_IMAGE = DATA_DIR / "evenements" / "marche_noel_trifouillis_2023.png"


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

    tokenizer = AutoTokenizer.from_pretrained("ucaslcl/GOT-OCR2_0", trust_remote_code=True)
    model = AutoModel.from_pretrained(
        "ucaslcl/GOT-OCR2_0",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="cuda",
        use_safetensors=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    model = model.eval()

    # ocr_type="ocr" donne le texte brut, "format" essaie de garder la mise en forme
    res = model.chat(tokenizer, str(image_path), ocr_type="ocr")
    print(res)
