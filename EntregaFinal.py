import json
import os
from collections import Counter
import ollama
from ultralytics import YOLO
import cv2
import torch
import tkinter as tk
from tkinter import filedialog, messagebox

COLORS = {
    "bg": "#FBEAEF",
    "panel": "#F3C4D2",
    "button": "#E27898",
    "button_hover": "#D94C76",
    "button_text": "#150409",
    "title": "#871D3C",
    "text_bg": "#FBEAEF",
    "text_fg": "#3B0C1A",
    "border": "#AD254D",
}


def SubirImagen(model, log_widget=None):
    img_path = filedialog.askopenfilename(
        title="Selecciona una imagen",
        filetypes=[("Imágenes", "*.jpg;*.jpeg;*.png;*.bmp")]
    )
    if img_path:
        log(log_widget, f"Imagen seleccionada:\n{img_path}\nProcesando...")
        results = model(img_path)
        results[0].show()
        json_data = results[0].to_json()

        with open("resultados.json", "w", encoding="utf-8") as f:
            f.write(json_data)

        log(log_widget, "Detección completada y resultados guardados en 'resultados.json'\n")
    else:
        log(log_widget, "No seleccionaste ninguna imagen.\n")


def ActivarCamara(model, log_widget=None):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        log(log_widget, "No se pudo abrir la cámara.\n")
        return
    else:
        log(log_widget, "Cámara detectada correctamente.\nPresiona 's' para capturar una imagen o 'ESC' para salir.\n")

    contador = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Predicción con YOLO
        results = model.predict(source=frame, conf=0.5, verbose=False)
        annotated_frame = results[0].plot()

        # Mostrar video
        cv2.imshow("Detección en vivo", annotated_frame)

        key = cv2.waitKey(1) & 0xFF

        # Guardar captura con 's'
        if key == ord('s'):
            os.makedirs("capturas", exist_ok=True)

            filename = f"capturas/captura_{contador}.jpg"
            cv2.imwrite(filename, annotated_frame)
            log(log_widget, f"Imagen guardada: {filename}\n")
            contador += 1

            results = model(filename)
            results[0].show()
            json_data = results[0].to_json()
            with open("resultados.json", "w", encoding="utf-8") as f:
                f.write(json_data)
            log(log_widget, "Resultados de la captura guardados en 'resultados.json'\n")

        # Salir con 'ESC'
        elif key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


def filtrar_nombres(data):
    """
    Recibe el JSON generado por YOLO (lista de detecciones)
    y devuelve una lista donde cada elemento es:
    {"name": "<alimento>"}
    """
    filtrado = []

    # Tu JSON es una LISTA, así que iteramos directamente
    for item in data:
        if isinstance(item, dict) and "name" in item:
            filtrado.append({"name": item["name"]})

    return filtrado

def calcular_nutricion(data):
    json_text = json.dumps(data, indent=2, ensure_ascii=False)

    prompt = f"""
Vas a recibir un archivo con los resultados de detección de objetos en una imagen.
Cada objeto tiene al menos un campo "name" que representa un alimento detectado CENTRATE EN ESE TAG

INSTRUCCIONES MUY IMPORTANTES:
- Usa únicamente el campo "name" para identificar los alimentos.
- Agrupa los objetos por "name" y cuenta cuántas veces aparece cada alimento.
- Estima las calorías TOTALES para la cantidad detectada de cada alimento.
- No expliques tu razonamiento.
- No comentes qué es el JSON, ni el dataset, ni la detección.

TAREA:
1. Identifica los alimentos mencionados y la cantidad de cada uno (contando repeticiones del campo "name").
2. Estima las calorías totales de cada alimento (para la cantidad detectada).
3. Calcula el total de calorías de todos los alimentos juntos.


Entrada de datos:
{json_text}
"""

    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )

    result = response["message"]["content"]
    return result


def CalcularInformacion(log_widget=None):
    if not os.path.exists("resultados.json"):
        messagebox.showwarning("Advertencia", "Primero debes analizar una imagen o capturar desde la cámara.")
        log(log_widget, "No se encontró 'resultados.json'. Analiza una imagen primero.\n")
        return

    log(log_widget, "Cargando resultados de 'resultados.json'...\n")
    with open("resultados.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    log(log_widget, "Calculando información nutricional...\n")
    filtrado = filtrar_nombres(data)
    resultado = calcular_nutricion(filtrado)

    log(log_widget, "\n=== RESULTADO DEL CÁLCULO CALÓRICO ===\n")
    log(log_widget, resultado + "\n")


def log(widget, text):
    """Escribe texto en el cuadro de logs y hace scroll hacia abajo."""
    if widget is not None:
        widget.configure(state="normal")
        widget.insert(tk.END, text)
        widget.see(tk.END)
        widget.configure(state="disabled")
    else:
        print(text, end='')

#Interfaz
def crear_interfaz(model):
    root = tk.Tk()
    root.title("Calories Counter - Detección de alimentos")
    root.configure(bg=COLORS["bg"])
    root.geometry("900x600")

    # Título
    title_label = tk.Label(
        root,
        text="Calories Counter",
        font=("Segoe UI", 24, "bold"),
        bg=COLORS["bg"],
        fg=COLORS["title"]
    )
    title_label.pack(pady=10)

    subtitle_label = tk.Label(
        root,
        text="Detección de alimentos y cálculo calórico",
        font=("Segoe UI", 12),
        bg=COLORS["bg"],
        fg=COLORS["text_fg"]
    )
    subtitle_label.pack(pady=(0, 15))

    # Marco principal
    main_frame = tk.Frame(root, bg=COLORS["panel"], bd=2, relief="ridge", highlightbackground=COLORS["border"],
                          highlightcolor=COLORS["border"], highlightthickness=2)
    main_frame.pack(fill="both", expand=True, padx=20, pady=10)

    # Frame de botones
    buttons_frame = tk.Frame(main_frame, bg=COLORS["panel"])
    buttons_frame.pack(side="left", fill="y", padx=20, pady=20)

    # Cuadro de logs
    text_frame = tk.Frame(main_frame, bg=COLORS["panel"])
    text_frame.pack(side="right", fill="both", expand=True, padx=20, pady=20)

    log_text = tk.Text(
        text_frame,
        bg=COLORS["text_bg"],
        fg=COLORS["text_fg"],
        font=("Consolas", 10),
        wrap="word",
        state="disabled"
    )
    log_text.pack(side="left", fill="both", expand=True)

    scrollbar = tk.Scrollbar(text_frame, command=log_text.yview)
    scrollbar.pack(side="right", fill="y")
    log_text.config(yscrollcommand=scrollbar.set)

    # Helper para botones con hover
    def make_button(parent, text, command):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=COLORS["button"],
            fg=COLORS["button_text"],
            activebackground=COLORS["button_hover"],
            activeforeground=COLORS["button_text"],
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            padx=20,
            pady=10,
            cursor="hand2"
        )

        def on_enter(e):
            btn["bg"] = COLORS["button_hover"]

        def on_leave(e):
            btn["bg"] = COLORS["button"]

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    # Botones
    btn_subir = make_button(
        buttons_frame,
        "Subir imagen",
        lambda: SubirImagen(model, log_text)
    )
    btn_subir.pack(fill="x", pady=5)

    btn_camara = make_button(
        buttons_frame,
        "Activar cámara",
        lambda: ActivarCamara(model, log_text)
    )
    btn_camara.pack(fill="x", pady=5)

    btn_calcular = make_button(
        buttons_frame,
        "Calcular información nutricional",
        lambda: CalcularInformacion(log_text)
    )
    btn_calcular.pack(fill="x", pady=5)

    btn_salir = make_button(
        buttons_frame,
        "Salir",
        root.destroy
    )
    btn_salir.pack(fill="x", pady=(30, 5))

    log(log_text, "Modelo cargado correctamente. Listo para usar.\n")

    root.mainloop()


if __name__ == "__main__":
    # Carga del modelo YOLO
    model_path = os.path.join("models", "best(2).pt")
    print("Cargando modelo YOLO...")
    model = YOLO(model_path)
    print("Modelo cargado.\n")

    # Lanzar interfaz gráfica
    crear_interfaz(model)