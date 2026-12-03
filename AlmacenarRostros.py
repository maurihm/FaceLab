import cv2
import os
import time

listaPersonas = ['Mauricio']
dataPath = f'{os.getcwd()}/dataset-face-lab'

for nombrePersona in listaPersonas:
    rostrosPath = dataPath + '/' + nombrePersona

    if not os.path.exists(rostrosPath):
        os.makedirs(rostrosPath)

        for seconds in range(5, 0, -1):
            print(f'Abriendo camara en {seconds}...')
            time.sleep(1)

        cap = cv2.VideoCapture(0)
        faceClassif = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            auxFrame = frame.copy()

            faces = faceClassif.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                rostro = auxFrame[y:y + h, x:x + w]
                rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(rostrosPath + '/rostro_{}.jpg'.format(count), rostro)
                count += 1

            cv2.imshow('frame', frame)

            k = cv2.waitKey(1)
            if k == 27 or count >= 500:
                print(f'Se capturaron {count} fotos')
                break

        cap.release()
        cv2.destroyAllWindows()
