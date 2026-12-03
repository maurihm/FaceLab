import json
import sys
import numpy as np
from PIL import Image, ImageOps
import requests

SERVER_URL = 'https://facelab-maurihm.onrender.com/v1/models/faces-model:predict'
classes_labels = ['Alessandro', 'Fernanda', 'Iris', 'Mauricio', 'Roberto']


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'dataset-face-lab/Mauricio/rostro_0.jpg'
    img = ImageOps.exif_transpose(Image.open(img_path)).convert('L')
    img = img.resize((150, 150))
    img_array = np.asarray(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)
    img_input = np.expand_dims(img_array, axis=0).tolist()

    predict_request = json.dumps({'instances': img_input})

    response = requests.post(SERVER_URL, data=predict_request)
    response.raise_for_status()
    prediction = response.json()['predictions']

    print(prediction[0])
    print(classes_labels)
    idx = np.argmax(prediction[0])
    print(idx)
    print('The predicted class is', classes_labels[idx])


if __name__ == '__main__':
    main()
