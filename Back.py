import json
import os
from collections import Counter
import ollama
from ultralytics import YOLO
from tkinter import Tk, filedialog
import cv2
import torch


def SubirImagen(model, img_path):
    if img_path:
        results = model(img_path)
        results[0].show()
        json_data = results[0].to_json()
            #print(json_data)
        with open("resultados.json", "w") as f:
         f.write(json_data)

    else:
            print("No seleccionaste ninguna imagen.")

def ActivarCamara(model):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return
    else:
        print("Cámara detectada correctamente.")
        print("Presiona 's' para capturar una imagen o 'ESC' para salir.")

    contador = 0  

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Predicción con YOLO
        results = model.predict(source=frame, conf=0.5, verbose=False)
        annotated_frame = results[0].plot()

        # Mostrar video
        cv2.imshow("Deteccion en vivo", annotated_frame)

        key = cv2.waitKey(1) & 0xFF

        # Guardar captura con 's'
        if key == ord('s'):
            # Crear carpeta de salida si no existe
            os.makedirs("capturas", exist_ok=True)

            filename = f"capturas/captura_{contador}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"Imagen guardada: {filename}")
            contador += 1
            results = model(filename)
            results[0].show()
            json_data = results[0].to_json()
            print(json_data)
            with open("resultados.json", "w") as f:
                f.write(json_data)

        # Salir con 'ESC'
        elif key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


def calcular_nutricion(data):
    json_text = json.dumps(data, indent=2, ensure_ascii=False)

    prompt = f"""
Eres un experto en nutrición.
A continuación tienes un JSON con los resultados de detección de objetos en una imagen.
Cada objeto tiene un campo 'name' que representa un alimento detectado.
FORMATO DE RESPUESTA (MUY IMPORTANTE):
Responde EXCLUSIVAMENTE a las preguntas, no añadas texto extra ni datos extra SOLO RESPONDE A LO QUE TE ESTOY PREGUNTANDO

Tu tarea:
1. Identifica los alimentos mencionados y la cantidad
2. Estima las calorias de cada uno de ellos
2. Devuelve el total final de calorías por alimento y despues devuelve la cantidad de calorias totales

Entrada de datos:
{json_text}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    result = response["message"]["content"]
    return result

def CalcularInformacion():
    print("Voy en informacion :p")
    with open("resultados.json", "r") as f:
        data = json.load(f)
    print("Voy a entrar a nutricion :p")
    resultado = calcular_nutricion(data)
    print("\n RESULTADO DEL CÁLCULO CALÓRICO:")
    print(resultado)



if __name__ == "__main__":
    model_path = os.path.join("models", "best(2).pt")
    model = YOLO(model_path)
    
    opcion = input("Selecciona una opcion: I para subir imagen, C para camara: ")
    if opcion=='C':
        ActivarCamara(model)
    elif opcion== 'I':
        Tk().withdraw()
        img_path = filedialog.askopenfilename(title="Selecciona una imagen")
        SubirImagen(model,img_path)

    
    CalcularInformacion()
    


