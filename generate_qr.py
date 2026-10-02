"""
Скрипт для генерации QR-кода на публичный адрес приложения Streamlit Cloud.
Использование:
    python generate_qr.py https://antifrod.streamlit.app
"""

import sys
import os

def create_qr(url: str, output_path: str = "qr_code.png"):
    try:
        import qrcode
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_H,
            box_size=10,
            border=4,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(output_path)
        print(f"[OK] QR-код успешно сохранен в файл: {output_path}")
    except ImportError:
        import urllib.request
        import urllib.parse
        encoded_url = urllib.parse.quote(url)
        api_url = f"https://api.qrserver.com/v1/create-qr-code/?size=400x400&data={encoded_url}"
        urllib.request.urlretrieve(api_url, output_path)
        print(f"[OK] QR-код успешно загружен и сохранен в файл: {output_path}")

if __name__ == "__main__":
    target_url = sys.argv[1] if len(sys.argv) > 1 else input("Введите URL развернутого приложения: ").strip()
    if not target_url:
        target_url = "https://share.streamlit.io"
    create_qr(target_url)
