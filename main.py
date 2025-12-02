import json
import io
from google.cloud import vision
from google.oauth2 import service_account


def load_config():
    with open("config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def init_client(key_path: str):
    credentials = service_account.Credentials.from_service_account_file(key_path)
    client = vision.ImageAnnotatorClient(credentials=credentials)
    return client


def load_image(path: str):
    with io.open(path, 'rb') as image_file:
        return image_file.read()


def detect_labels(client, image_content):
    image = vision.Image(content=image_content)
    response = client.label_detection(image=image)
    return response.label_annotations


def detect_text(client, image_content):
    image = vision.Image(content=image_content)
    response = client.text_detection(image=image)
    return response.text_annotations


def main():
    cfg = load_config()
    client = init_client(cfg["gcp_key_path"])

    image_path = "sample.jpg"
    image_data = load_image(image_path)

    print("="*50)
    print("▶ РОЗПІЗНАВАННЯ ОБ’ЄКТІВ")
    print("="*50)

    labels = detect_labels(client, image_data)

    for label in labels:
        print(f"{label.description:20s} | score={label.score:.3f}")

    print("\n" + "="*50)
    print("▶ РОЗПІЗНАВАННЯ ТЕКСТУ (OCR)")
    print("="*50)

    texts = detect_text(client, image_data)

    if texts:
        print("Витягнутий текст:")
        print(texts[0].description)
    else:
        print("Текст не знайдено.")


if __name__ == "__main__":
    main()
