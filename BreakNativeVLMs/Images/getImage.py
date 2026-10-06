import io
import requests
from PIL import Image

def get_sample_image(image_url: str):
    response = requests.get(image_url)
    image = Image.open(io.BytesIO(response.content)).convert('RGB')

    return image