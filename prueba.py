import sys
import queue
import sounddevice as sd
import json
import threading
import socket
import qrcode
from PIL import Image
from flask import Flask, Response, render_template_string, request
from vosk import Model, KaldiRecognizer
import argostranslate.package
import argostranslate.translate
import time
from io import StringIO, BytesIO
from docx import Document
import requests
from datetime import datetime
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QDesktopWidget, QDialog, QHBoxLayout
from PyQt5.QtGui import QPixmap, QImage, QFont, QPainter, QPainterPath, QColor, QPen
from PyQt5.QtCore import Qt, QRectF

# ---- Configuración Vosk ----
model = Model("vosk-model-es-0.42")
rec = KaldiRecognizer(model, 16000)
q = queue.Queue(maxsize=10)
transcripcion = ""
current_partial = ""
last_update = 0
client_ai_responses = {}  # Diccionario para respuestas de IA por cliente

# ---- Configuración de la IA local (Mistral-7B-Instruct con Ollama) ----
OLLAMA_API_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral:7b-instruct-q4_K_M"

def check_ollama():
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                print(f"Modelos disponibles en Ollama: {[model['name'] for model in models]}")
                if any(model["name"] == MODEL_NAME for model in models):
                    print(f"Modelo {MODEL_NAME} encontrado en Ollama.")
                    return True
                else:
                    print(f"Intento {attempt + 1}: El modelo {MODEL_NAME} no está disponible en Ollama.")
            else:
                print(f"Intento {attempt + 1}: No se pudo conectar a Ollama (código {response.status_code}).")
        except Exception as e:
            print(f"Intento {attempt + 1}: Error al conectar con Ollama: {e}")
        if attempt < max_retries - 1:
            time.sleep(2)
    return False

ollama_available = check_ollama()

# ---- Selección de micrófono ----
devices = sd.query_devices()
input_devices = [(i, dev['name']) for i, dev in enumerate(devices) if dev["max_input_channels"] > 0]
for i, name in input_devices:
    print(f"{i}: {name}")
device_index = int(input("\nIngresa el número del micrófono: "))

# ---- Inicializar Argos Translate ----
def setup_argos():
    try:
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        for lang in ["en", "fr", "de"]:
            package = next((p for p in available_packages if p.from_code == "es" and p.to_code == lang), None)
            if package:
                argostranslate.package.install_from_path(package.download())
        print("Paquetes de traducción instalados correctamente.")
    except Exception as e:
        print(f"Error al instalar paquetes de traducción: {e}")
setup_argos()

installed_languages = argostranslate.translate.get_installed_languages()
source_lang = next((l for l in installed_languages if l.code == "es"), None)
if not source_lang:
    print("Error: No se encontró el idioma fuente 'es'. Verifica la instalación de Argos Translate.")
translation_cache = {}

# ---- Función de callback de audio ----
def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    try:
        q.put_nowait(bytes(indata))
    except queue.Full:
        pass

# ---- Escuchar micrófono ----
def escuchar():
    global transcripcion, current_partial
    with sd.RawInputStream(samplerate=16000, blocksize=4000, dtype='int16',
                           channels=1, callback=callback, device=device_index):
        print("🎧 Escuchando...")
        while True:
            try:
                data = q.get_nowait()
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    if result.get("text"):
                        transcripcion += result["text"] + " "
                        current_partial = ""
                        print(">>", result["text"])
                else:
                    parcial = json.loads(rec.PartialResult())
                    if parcial.get("partial"):
                        current_partial = parcial["partial"]
                        print("~", current_partial, end="\r")
                actualizar_stream()
            except queue.Empty:
                time.sleep(0.01)

# ---- Procesar pregunta a la IA con Ollama ----
def process_ai_question(question, client_id):
    if not ollama_available:
        client_ai_responses[client_id] = "Error: Ollama no está disponible. Asegúrate de que el servidor esté ejecutándose."
        print(client_ai_responses[client_id])
        actualizar_stream()
        return
    if not question.strip():
        client_ai_responses[client_id] = "Error: La pregunta está vacía. Por favor, escribe una pregunta."
        print(client_ai_responses[client_id])
        actualizar_stream()
        return
    max_retries = 2
    for attempt in range(max_retries):
        try:
            context = transcripcion.strip() or "No hay contexto disponible."
            prompt = (
                "Eres un asistente que responde en español de forma clara y concreta, "
                f"usando el siguiente texto como referencia:\n\n{context}\n\n"
                f"Pregunta: {question}\n"
                "Respuesta:"
            )
            payload = {
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 512
                }
            }
            response = requests.post(OLLAMA_API_URL, json=payload, timeout=30)
            if response.status_code == 200:
                client_ai_responses[client_id] = response.json().get("response", "No se recibió respuesta válida.").strip()
                print(f"Respuesta de Ollama para cliente {client_id}: {client_ai_responses[client_id]}")
                break
            else:
                client_ai_responses[client_id] = f"Error en la API de Ollama: Código {response.status_code}. Detalle: {response.text}"
                print(f"Error en Ollama: {response.text}")
                if attempt == max_retries - 1:
                    actualizar_stream()
                    return
        except requests.exceptions.Timeout:
            client_ai_responses[client_id] = "Error: La consulta a Ollama excedió el tiempo límite."
            print(client_ai_responses[client_id])
            if attempt == max_retries - 1:
                actualizar_stream()
                return
        except requests.exceptions.RequestException as e:
            client_ai_responses[client_id] = f"Error al conectar con Ollama: {str(e)}"
            print(f"Error en Ollama: {e}")
            if attempt == max_retries - 1:
                actualizar_stream()
                return
        except Exception as e:
            client_ai_responses[client_id] = f"Error inesperado al procesar la pregunta: {str(e)}"
            print(f"Error inesperado: {e}")
            actualizar_stream()
            return
    actualizar_stream()

# ---- Obtener IP local ----
def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip

# ---- Flask ----
app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
clientes_idioma = {}
clientes_idioma_acumulado = {}
last_streamed = {}

pagina_html = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>STTTVAR - Subtítulos en Vivo</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <style>
        :root {
            --bg-color: #f5f7fa;
            --bg-gradient: linear-gradient(135deg, #e6e9f0, #f5f7fa);
            --text-color: #1a202c;
            --subtitulo-color: #2b6cb0;
            --container-bg: #ffffff;
            --border-color: #e2e8f0;
            --accent-color: #3182ce;
            --button-hover: #2b6cb0;
            --shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
            --mic-icon-color: #2b6cb0;
            --panel-bg: #edf2f7;
            --panel-hover: #e2e8f0;
            --button-gradient: linear-gradient(135deg, #4a90e2, #00c4cc);
            --button-gradient-hover: linear-gradient(135deg, #00c4cc, #4a90e2);
            --popup-bg: #ffffff;
            --popup-shadow: 0 8px 24px rgba(0, 0, 0, 0.2);
        }
        .dark-theme {
            --bg-color: #121212;
            --bg-gradient: linear-gradient(135deg, #1c2526, #121212);
            --text-color: #e0e0e0;
            --subtitulo-color: #4a90e2;
            --container-bg: #1e1e1e;
            --border-color: #333333;
            --accent-color: #4a90e2;
            --button-hover: #6ab0ff;
            --shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
            --mic-icon-color: #4a90e2;
            --panel-bg: #1e1e1e;
            --panel-hover: #333333;
            --button-gradient: linear-gradient(135deg, #4a90e2, #00c4cc);
            --button-gradient-hover: linear-gradient(135deg, #00c4cc, #4a90e2);
            --popup-bg: #1e1e1e;
            --popup-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
        }
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        body {
            font-family: 'Inter', sans-serif;
            background: var(--bg-gradient);
            color: var(--text-color);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 20px;
            transition: background 0.3s ease, color 0.3s ease;
        }
        .container {
            max-width: 900px;
            width: 100%;
            background: var(--container-bg);
            border-radius: 12px;
            padding: 24px;
            box-shadow: var(--shadow);
            transition: background 0.3s ease, box-shadow 0.3s ease;
            position: relative;
        }
        h1 {
            text-align: center;
            font-size: 2.25rem;
            font-weight: 700;
            margin-bottom: 24px;
            color: var(--text-color);
            letter-spacing: -0.025em;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }
        h1 i {
            font-size: 1.5rem;
            color: var(--mic-icon-color);
            animation: pulse 2s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.1); }
            100% { transform: scale(1); }
        }
        #subtitulo {
            font-size: 1.75rem;
            font-weight: 600;
            color: var(--subtitulo-color);
            background: rgba(0, 0, 0, 0.05);
            padding: 16px;
            border-radius: 8px;
            min-height: 80px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.3s ease;
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.05);
            margin-bottom: 20px;
        }
        #acumulado, #ai_response {
            font-size: 1.125rem;
            font-weight: 400;
            background: rgba(0, 0, 0, 0.03);
            padding: 16px;
            border-radius: 8px;
            min-height: 150px;
            max-height: 300px;
            overflow-y: auto;
            border: 1px solid var(--border-color);
            white-space: pre-wrap;
            transition: all 0.3s ease;
            margin-bottom: 20px;
            position: relative;
        }
        #ai_response.hidden {
            display: none;
        }
        #ai_response.placeholder::before {
            content: "Esperando respuesta...";
            color: var(--text-color);
            opacity: 0.5;
            font-style: italic;
        }
        #ai_question {
            width: 90%;
            padding: 10px;
            font-size: 1rem;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            margin-bottom: 10px;
            transition: all 0.3s ease;
            height: 34px; /* Alto fijo para coincidir con el botón */
            box-sizing: border-box;
        }
        #ai_question:focus {
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(74, 144, 226, 0.3);
        }
        .question-section {
            display: flex;
            gap: 4px;
            align-items: center;
            justify-content: space-between;
        }
        #sendQuestion {
            width: 10%;
            height: 34px; /* Mismo alto que #ai_question */
            background: var(--button-gradient);
            color: #fff;
            border: 1px solid rgba(255, 255, 255, 0.2);
            padding: 6px 8px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 500;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 4px;
            text-align: center;
            transition: all 0.2s ease;
        }
        #sendQuestion i {
            font-size: 0.9rem; /* Ícono más prominente */
        }
        #sendQuestion:hover {
            background: var(--button-gradient-hover);
            transform: scale(1.15);
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            filter: brightness(1.1);
        }
        .copy-button {
            position: absolute;
            top: 8px;
            right: 8px;
            background: var(--button-gradient);
            color: #fff;
            border: none;
            border-radius: 50%;
            width: 26px;
            height: 26px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .copy-button i {
            font-size: 0.9rem;
        }
        .copy-button:hover {
            background: var(--button-gradient-hover);
            transform: scale(1.05);
        }
        .top-right-buttons {
            position: absolute;
            top: 16px;
            right: 16px;
            display: flex;
            gap: 8px;
        }
        .top-right-buttons button {
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            padding: 0;
            background: var(--button-gradient);
            color: #fff;
            border: none;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        .top-right-buttons button:hover {
            background: var(--button-gradient-hover);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        }
        .popup-menu {
            display: none;
            position: absolute;
            top: 60px;
            right: 16px;
            background: var(--popup-bg);
            border-radius: 8px;
            box-shadow: var(--popup-shadow);
            padding: 16px;
            z-index: 1000;
            width: 300px;
        }
        .popup-menu.active {
            display: block;
        }
        .popup-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }
        .popup-header h2 {
            font-size: 1.25rem;
            font-weight: 600;
        }
        .close-popup {
            background: var(--button-gradient);
            border: none;
            border-radius: 50%;
            width: 28px;
            height: 28px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            color: #fff;
            font-size: 1rem;
            padding: 6px;
            transition: all 0.15s ease;
        }
        .close-popup:hover {
            background: var(--button-gradient-hover);
            transform: scale(1.05);
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }
        .popup-content {
            display: grid;
            gap: 12px;
        }
        label {
            font-size: 0.875rem;
            font-weight: 500;
            color: var(--text-color);
            margin-bottom: 8px;
            display: block;
        }
        select, button, input[type="text"] {
            padding: 10px;
            font-size: 0.9rem;
            font-weight: 500;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            background: var(--container-bg);
            color: var(--text-color);
            width: 100%;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        select:hover, button:hover, input[type="text"]:hover {
            border-color: var(--accent-color);
            box-shadow: 0 0 8px rgba(74, 144, 226, 0.2);
        }
        select:focus, input[type="text"]:focus {
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(74, 144, 226, 0.3);
        }
        button {
            background: var(--button-gradient);
            color: #fff;
            border: none;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        button:hover {
            background: var(--button-gradient-hover);
            transform: translateY(-2px);
        }
        .export-section {
            display: none;
            flex-direction: column;
            gap: 8px;
            padding: 10px;
            background: rgba(0, 0, 0, 0.05);
            border-radius: 8px;
            margin-top: 8px;
        }
        .export-section.active {
            display: flex;
        }
        .export-section input[type="text"] {
            font-size: 0.9rem;
        }
        .export-section button {
            padding: 10px;
        }
        .status {
            font-size: 0.875rem;
            font-weight: 500;
            color: #48bb78;
            text-align: center;
            margin-top: 16px;
            opacity: 0;
            animation: fadeIn 0.5s forwards;
        }
        .status.error {
            color: #f56565;
        }
        @keyframes fadeIn {
            to { opacity: 1; }
        }
        @media (max-width: 600px) {
            h1 { font-size: 1.75rem; }
            h1 i { font-size: 1.25rem; }
            #subtitulo { font-size: 1.25rem; min-height: 60px; }
            #acumulado, #ai_response { font-size: 1rem; min-height: 120px; }
            .container { padding: 16px; }
            .popup-menu { width: 90%; right: 5%; top: 70px; }
            .top-right-buttons { top: 12px; right: 12px; }
            .top-right-buttons button { width: 36px; height: 36px; font-size: 1rem; }
            select, button, input[type="text"] { padding: 8px; font-size: 0.85rem; }
            #ai_question { width: 100%; font-size: 0.9rem; height: 32px; }
            #sendQuestion { width: 100%; font-size: 0.7rem; height: 32px; padding: 4px 6px; }
            #sendQuestion i { font-size: 0.8rem; }
            .copy-button { width: 24px; height: 24px; font-size: 0.8rem; }
            .close-popup { width: 24px; height: 24px; font-size: 0.9rem; padding: 5px; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="top-right-buttons">
            <button id="themeToggle" onclick="toggleTheme()" title="Cambiar tema"><span class="theme-icon">☀️</span></button>
            <button class="settings-button" onclick="togglePopup()" title="Opciones"><i class="fas fa-cog"></i></button>
        </div>
        <h1><i class="fas fa-microphone"></i> STTTVAR</h1>
        <div id="subtitulo"></div>
        <div id="acumulado" style="position: relative;">
            <button class="copy-button" onclick="copyText('acumulado')" title="Copiar texto acumulado"><i class="fas fa-copy"></i></button>
        </div>
        <div class="question-section">
            <input type="text" id="ai_question" placeholder="Haz una pregunta a la IA basada en el texto acumulado">
            <button id="sendQuestion"><i class="fas fa-paper-plane"></i> Enviar</button>
        </div>
        <div id="ai_response" class="hidden" style="position: relative;">
            <button class="copy-button" onclick="copyText('ai_response')" title="Copiar respuesta de IA"><i class="fas fa-copy"></i></button>
        </div>
        <div class="popup-menu" id="popupMenu">
            <div class="popup-header">
                <h2>Opciones</h2>
                <button class="close-popup" onclick="togglePopup()"><i class="fas fa-times"></i></button>
            </div>
            <div class="popup-content">
                <div>
                    <label for="idioma">Idioma de Subtítulos</label>
                    <select id="idioma" onchange="cambiarIdioma(this.value)">
                        <option value="es">Español</option>
                        <option value="en">Inglés</option>
                        <option value="fr">Francés</option>
                        <option value="de">Alemán</option>
                    </select>
                </div>
                <div>
                    <label for="idiomaAcumulado">Idioma de Texto Acumulado</label>
                    <select id="idiomaAcumulado" onchange="cambiarIdiomaAcumulado(this.value)">
                        <option value="es">Español</option>
                        <option value="en">Inglés</option>
                        <option value="fr">Francés</option>
                        <option value="de">Alemán</option>
                    </select>
                </div>
                <div>
                    <label for="fontSize">Tamaño de Fuente</label>
                    <select id="fontSize" onchange="adjustFontSize(this.value)">
                        <option value="12">12</option>
                        <option value="14">14</option>
                        <option value="16">16</option>
                        <option value="18">18</option>
                        <option value="20">20</option>
                        <option value="24" selected>24</option>
                        <option value="28">28</option>
                        <option value="32">32</option>
                        <option value="36">36</option>
                    </select>
                </div>
                <button onclick="limpiarTexto()"><i class="fas fa-eraser"></i> Limpiar Texto</button>
                <button onclick="toggleExportSection()"><i class="fas fa-download"></i> Exportar a:</button>
                <div class="export-section" id="exportSection">
                    <label for="exportFormat">Formato</label>
                    <select id="exportFormat">
                        <option value="txt">TXT</option>
                        <option value="docx">DOCX</option>
                    </select>
                    <label for="exportFilename">Nombre del archivo</label>
                    <input type="text" id="exportFilename" placeholder="transcripcion">
                    <button onclick="descargarTranscripcion()"><i class="fas fa-save"></i> Exportar</button>
                </div>
            </div>
        </div>
        <div class="status" id="status">Conectado</div>
    </div>

    <script>
        let client_id = Math.random().toString(36).substr(2, 9);
        let source = new EventSource("/stream?client_id=" + client_id);
        source.onmessage = function(event) {
            let data = JSON.parse(event.data);
            document.getElementById("subtitulo").textContent = data.subtitulo;
            document.getElementById("acumulado").textContent = data.acumulado;
            let aiResponseDiv = document.getElementById("ai_response");
            if (data.ai_response) {
                aiResponseDiv.classList.remove("hidden", "placeholder");
                aiResponseDiv.textContent = data.ai_response;
                document.getElementById("status").textContent = data.ai_response.startsWith("Error") ? data.ai_response : "Respuesta recibida";
                document.getElementById("status").classList.toggle("error", data.ai_response.startsWith("Error"));
                document.getElementById("status").style.animation = "fadeIn 0.5s";
            }
            if (!data.ai_response) {
                document.getElementById("status").textContent = "Conectado";
                document.getElementById("status").classList.remove("error");
                document.getElementById("status").style.animation = "fadeIn 0.5s";
            }
        };
        source.onerror = function() {
            document.getElementById("status").textContent = "Desconectado. Reconectando...";
            document.getElementById("status").classList.add("error");
            document.getElementById("status").style.animation = "fadeIn 0.5s";
        };

        function cambiarIdioma(value) {
            fetch("/set_language/" + client_id + "/" + value, { method: 'POST' })
                .then(response => {
                    console.log("Idioma de subtítulos cambiado a: " + value);
                    document.getElementById("status").textContent = `Idioma subtítulos: ${value}`;
                    document.getElementById("status").classList.remove("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                })
                .catch(error => console.error("Error al cambiar idioma de subtítulos:", error));
        }

        function cambiarIdiomaAcumulado(value) {
            fetch("/set_language_acumulado/" + client_id + "/" + value, { method: 'POST' })
                .then(response => {
                    console.log("Idioma de texto acumulado cambiado a: " + value);
                    document.getElementById("status").textContent = `Idioma acumulado: ${value}`;
                    document.getElementById("status").classList.remove("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                })
                .catch(error => console.error("Error al cambiar idioma de acumulado:", error));
        }

        function limpiarTexto() {
            fetch("/clear_text/" + client_id, { method: 'POST' })
                .then(response => {
                    console.log("Texto limpiado");
                    document.getElementById("status").textContent = "Texto limpiado";
                    document.getElementById("status").classList.remove("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                    let aiResponseDiv = document.getElementById("ai_response");
                    aiResponseDiv.classList.add("hidden");
                    aiResponseDiv.textContent = "";
                })
                .catch(error => console.error("Error al limpiar texto:", error));
        }

        function copyText(elementId) {
            const text = document.getElementById(elementId).textContent;
            navigator.clipboard.writeText(text).then(() => {
                document.getElementById("status").textContent = "Texto copiado al portapapeles";
                document.getElementById("status").classList.remove("error");
                document.getElementById("status").style.animation = "fadeIn 0.5s";
            }).catch(error => {
                console.error("Error al copiar texto:", error);
                document.getElementById("status").textContent = "Error al copiar texto";
                document.getElementById("status").classList.add("error");
                document.getElementById("status").style.animation = "fadeIn 0.5s";
            });
        }

        function toggleExportSection() {
            const exportSection = document.getElementById("exportSection");
            exportSection.classList.toggle("active");
        }

        function descargarTranscripcion() {
            const format = document.getElementById("exportFormat").value;
            const nombreArchivo = document.getElementById("exportFilename").value || "transcripcion";
            fetch(`/download_${format}/` + client_id + "/" + encodeURIComponent(nombreArchivo), { method: 'POST' })
                .then(response => response.blob())
                .then(blob => {
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = nombreArchivo + "." + format;
                    a.click();
                    URL.revokeObjectURL(url);
                    document.getElementById("status").textContent = `${format.toUpperCase()} descargado`;
                    document.getElementById("status").classList.remove("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                    toggleExportSection();
                })
                .catch(error => {
                    console.error(`Error al descargar ${format}:`, error);
                    document.getElementById("status").textContent = `Error al descargar ${format}`;
                    document.getElementById("status").classList.add("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                });
        }

        function toggleTheme() {
            document.body.classList.toggle('dark-theme');
            const isDark = document.body.classList.contains('dark-theme');
            localStorage.setItem('theme', isDark ? 'dark' : 'light');
            document.getElementById("status").textContent = `Tema ${isDark ? 'oscuro' : 'claro'} activado`;
            document.getElementById("status").classList.remove("error");
            document.getElementById("status").style.animation = "fadeIn 0.5s";
            document.querySelector('#themeToggle .theme-icon').textContent = isDark ? '☀️' : '🌙';
        }

        function adjustFontSize(size) {
            document.getElementById("subtitulo").style.fontSize = `${size}px`;
            document.getElementById("acumulado").style.fontSize = `${Math.max(12, size * 0.7)}px`;
            document.getElementById("ai_response").style.fontSize = `${Math.max(12, size * 0.7)}px`;
            document.getElementById("status").textContent = `Tamaño de fuente: ${size}px`;
            document.getElementById("status").classList.remove("error");
            document.getElementById("status").style.animation = "fadeIn 0.5s";
        }

        function togglePopup() {
            const popup = document.getElementById('popupMenu');
            popup.classList.toggle('active');
            document.getElementById("exportSection").classList.remove("active");
        }

        function sendQuestion() {
            const question = document.getElementById("ai_question").value;
            if (question.trim()) {
                let aiResponseDiv = document.getElementById("ai_response");
                aiResponseDiv.classList.remove("hidden");
                aiResponseDiv.classList.add("placeholder");
                aiResponseDiv.textContent = "";
                fetch("/ask_ai/" + client_id, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question: question })
                })
                .then(response => {
                    console.log("Pregunta enviada a la IA");
                    document.getElementById("status").textContent = "Pregunta enviada a la IA";
                    document.getElementById("status").classList.remove("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                })
                .catch(error => {
                    console.error("Error al enviar pregunta:", error);
                    document.getElementById("status").textContent = "Error al enviar pregunta";
                    document.getElementById("status").classList.add("error");
                    document.getElementById("status").style.animation = "fadeIn 0.5s";
                });
            } else {
                document.getElementById("status").textContent = "Por favor, escribe una pregunta";
                document.getElementById("status").classList.add("error");
                document.getElementById("status").style.animation = "fadeIn 0.5s";
            }
        }

        // Enviar pregunta al presionar Enter
        document.getElementById("ai_question").addEventListener("keypress", function(event) {
            if (event.key === "Enter") {
                sendQuestion();
            }
        });

        // Enviar pregunta al hacer clic en el botón
        document.getElementById("sendQuestion").addEventListener("click", sendQuestion);

        // Cargar tema guardado
        if (localStorage.getItem('theme') === 'dark') {
            document.body.classList.add('dark-theme');
            document.querySelector('#themeToggle .theme-icon').textContent = '☀️';
        } else {
            document.querySelector('#themeToggle .theme-icon').textContent = '🌙';
        }
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(pagina_html)

@app.route("/stream")
def stream():
    def event_stream(client_id):
        last_text = ""
        while True:
            global transcripcion, current_partial
            idioma_sub = clientes_idioma.get(client_id, "es")
            idioma_acum = clientes_idioma_acumulado.get(client_id, "es")
            subtitulo_text = current_partial
            acumulado_text = transcripcion
            ai_response_text = client_ai_responses.get(client_id, "")

            cache_key_sub = f"{current_partial}:{idioma_sub}"
            if cache_key_sub in translation_cache:
                subtitulo_text = translation_cache[cache_key_sub]
            elif current_partial.strip() and source_lang:
                try:
                    target_language = next((l for l in installed_languages if l.code == idioma_sub), None)
                    if target_language:
                        subtitulo_text = source_lang.get_translation(target_language).translate(current_partial)
                        translation_cache[cache_key_sub] = subtitulo_text
                        print(f"Traducido subtítulo a {idioma_sub}: {subtitulo_text}")
                    else:
                        print(f"Error: No se encontró idioma destino '{idioma_sub}' para subtítulos")
                except Exception as e:
                    print(f"Error en traducción de subtítulo a {idioma_sub}: {e}")
                    subtitulo_text = current_partial

            cache_key_acum = f"{transcripcion}:{idioma_acum}"
            if cache_key_acum in translation_cache:
                acumulado_text = translation_cache[cache_key_acum]
            elif transcripcion.strip() and source_lang and idioma_acum != "es":
                try:
                    target_language = next((l for l in installed_languages if l.code == idioma_acum), None)
                    if target_language:
                        acumulado_text = source_lang.get_translation(target_language).translate(transcripcion)
                        translation_cache[cache_key_acum] = acumulado_text
                        print(f"Traducido acumulado a {idioma_acum}: {acumulado_text}")
                    else:
                        print(f"Error: No se encontró idioma destino '{idioma_acum}' para acumulado")
                except Exception as e:
                    print(f"Error en traducción de acumulado a {idioma_acum}: {e}")
                    acumulado_text = transcripcion

            current_time = time.time()
            if (transcripcion != last_text or subtitulo_text != last_streamed.get(client_id, "") or
                ai_response_text != last_streamed.get(client_id + "_ai", "")) and \
               (current_time - last_streamed.get(client_id + "_time", 0) > 0.1):
                last_text = transcripcion
                last_streamed[client_id] = subtitulo_text
                last_streamed[client_id + "_ai"] = ai_response_text
                last_streamed[client_id + "_time"] = current_time
                data = {
                    "subtitulo": subtitulo_text,
                    "acumulado": acumulado_text,
                    "ai_response": ai_response_text
                }
                yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.05)

    client_id = request.args.get("client_id", "default")
    return Response(event_stream(client_id), mimetype="text/event-stream")

@app.route("/set_language/<client_id>/<lang>", methods=['POST'])
def set_language(client_id, lang):
    clientes_idioma[client_id] = lang
    print(f"Cliente {client_id} cambió idioma de subtítulos a {lang}")
    return "OK"

@app.route("/set_language_acumulado/<client_id>/<lang>", methods=['POST'])
def set_language_acumulado(client_id, lang):
    clientes_idioma_acumulado[client_id] = lang
    print(f"Cliente {client_id} cambió idioma de texto acumulado a {lang}")
    return "OK"

@app.route("/clear_text/<client_id>", methods=['POST'])
def clear_text(client_id):
    global transcripcion, current_partial
    transcripcion = ""
    current_partial = ""
    client_ai_responses[client_id] = ""
    last_streamed[client_id] = ""
    last_streamed[client_id + "_ai"] = ""
    print(f"Cliente {client_id} limpió el texto")
    return "OK"

@app.route("/ask_ai/<client_id>", methods=['POST'])
def ask_ai(client_id):
    data = request.get_json()
    question = data.get("question", "")
    process_ai_question(question, client_id)
    return "OK"

@app.route("/download_txt/<client_id>/<filename>", methods=['POST'])
def download_txt(client_id, filename):
    global transcripcion
    idioma_acum = clientes_idioma_acumulado.get(client_id, "es")
    acumulado_text = transcripcion

    if idioma_acum != "es":
        cache_key = f"{transcripcion}:{idioma_acum}"
        if cache_key in translation_cache:
            acumulado_text = translation_cache[cache_key]
        elif transcripcion.strip() and source_lang:
            try:
                target_language = next((l for l in installed_languages if l.code == idioma_acum), None)
                if target_language:
                    acumulado_text = source_lang.get_translation(target_language).translate(transcripcion)
                    translation_cache[cache_key] = acumulado_text
            except Exception as e:
                print(f"Error en traducción para TXT a {idioma_acum}: {e}")

    buffer = StringIO()
    buffer.write(f"Transcripción de Subtítulos en Vivo\n\n")
    buffer.write(f"Nombre del archivo: {filename}\n")
    buffer.write(f"Fecha y hora de grabación: {datetime.now().strftime('%d de %B de %Y, %I:%M %p')}\n\n")
    buffer.write("Transcripción:\n")
    buffer.write(acumulado_text)
    txt = buffer.getvalue()
    buffer.close()
    return Response(txt, mimetype='text/plain', headers={'Content-Disposition': f'attachment; filename={filename}.txt'})

@app.route("/download_docx/<client_id>/<filename>", methods=['POST'])
def download_docx(client_id, filename):
    global transcripcion
    idioma_acum = clientes_idioma_acumulado.get(client_id, "es")
    acumulado_text = transcripcion

    if idioma_acum != "es":
        cache_key = f"{transcripcion}:{idioma_acum}"
        if cache_key in translation_cache:
            acumulado_text = translation_cache[cache_key]
        elif transcripcion.strip() and source_lang:
            try:
                target_language = next((l for l in installed_languages if l.code == idioma_acum), None)
                if target_language:
                    acumulado_text = source_lang.get_translation(target_language).translate(transcripcion)
                    translation_cache[cache_key] = acumulado_text
            except Exception as e:
                print(f"Error en traducción para DOCX a {idioma_acum}: {e}")

    doc = Document()
    doc.add_heading("Transcripción de Subtítulos en Vivo", 0)
    doc.add_paragraph(f"Nombre del archivo: {filename}")
    doc.add_paragraph(f"Fecha y hora de grabación: {datetime.now().strftime('%d de %B de %Y, %I:%M %p')}")
    doc.add_heading("Transcripción:", level=1)
    doc.add_paragraph(acumulado_text)

    buffer = BytesIO()
    doc.save(buffer)
    docx = buffer.getvalue()
    buffer.close()
    return Response(docx, mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                    headers={'Content-Disposition': f'attachment; filename={filename}.docx'})

# ---- Actualizar texto para SSE ----
def actualizar_stream():
    pass

# ---- PyQt5 QR Dialog with Rounded Red Border ----
class QRDialog(QDialog):
    def __init__(self, qr_image, url):
        super().__init__()
        self.setWindowTitle("Código QR")
        self.setFixedSize(350, 450)
        self.setWindowFlags(Qt.FramelessWindowHint)  # Remove default window controls
        self.setAttribute(Qt.WA_TranslucentBackground)  # Transparent background for rounded corners
        self.center_window()

        # Main Layout
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(20)
        layout.setContentsMargins(30, 30, 30, 30)
        self.setLayout(layout)

        # Close Button (Top-Right)
        close_button = QPushButton("X")
        close_button.setFixedSize(30, 30)
        close_button.clicked.connect(self.close)
        close_button.setStyleSheet("""
            QPushButton {
                font-family: 'Inter', sans-serif;
                font-size: 16px;
                font-weight: bold;
                color: #ffffff;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #D65A51, stop:1 #BF4C43);
                border: none;
                border-radius: 15px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #BF4C43, stop:1 #D65A51);
                box-shadow: 0 4px 12px rgba(191, 76, 67, 0.2);
            }
        """)
        close_layout = QHBoxLayout()
        close_layout.addStretch()
        close_layout.addWidget(close_button)
        layout.addLayout(close_layout)

        # Logo and Title
        logo_layout = QHBoxLayout()
        logo_layout.setAlignment(Qt.AlignCenter)
        logo_label = QLabel("🎤")
        logo_label.setFont(QFont("Inter", 20))
        logo_label.setStyleSheet("color: #BF4C43;")
        logo_layout.addWidget(logo_label)
        title_label = QLabel("STTTVAR")
        title_label.setFont(QFont("Inter", 16, QFont.Bold))
        title_label.setStyleSheet("color: #ffffff;")
        logo_layout.addWidget(title_label)
        layout.addLayout(logo_layout)

        # Instruction Label
        instruction_label = QLabel("Escanea el Código QR")
        instruction_label.setFont(QFont("Inter", 12, QFont.Bold))
        instruction_label.setStyleSheet("color: #ffffff;")
        instruction_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(instruction_label)

        # QR Code
        qr_label = QLabel()
        # Convert PIL Image to QImage
        buffer = BytesIO()
        qr_image.save(buffer, format="PNG")
        qim = QImage()
        qim.loadFromData(buffer.getvalue(), "PNG")
        qr_label.setPixmap(QPixmap.fromImage(qim).scaled(200, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        qr_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(qr_label)

        # URL and Copy Button
        url_layout = QHBoxLayout()
        url_layout.setAlignment(Qt.AlignCenter)
        url_layout.setSpacing(10)
        url_label = QLabel(f"{url}")
        url_label.setFont(QFont("Inter", 10))
        url_label.setStyleSheet("color: #ffffff; padding: 5px; background: rgba(255, 255, 255, 0.1); border-radius: 5px; max-width: 200px;")
        url_label.setAlignment(Qt.AlignCenter)
        url_label.setWordWrap(True)
        url_layout.addWidget(url_label)

        copy_button = QPushButton("Copiar")
        copy_button.setFixedWidth(80)
        copy_button.clicked.connect(lambda: self.copy_ip(url))
        copy_button.setStyleSheet("""
            QPushButton {
                font-family: 'Inter', sans-serif;
                font-size: 12px;
                font-weight: 600;
                color: #ffffff;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #D65A51, stop:1 #BF4C43);
                border: none;
                border-radius: 8px;
                padding: 8px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #BF4C43, stop:1 #D65A51);
                box-shadow: 0 4px 12px rgba(191, 76, 67, 0.2);
            }
        """)
        url_layout.addWidget(copy_button)
        layout.addLayout(url_layout)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        rect = QRectF(0, 0, self.width(), self.height())
        path.addRoundedRect(rect, 20, 20)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#404040"))
        painter.drawPath(path)
        painter.setPen(QPen(QColor("#BF4C43"), 4))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

    def center_window(self):
        qr = self.frameGeometry()
        cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp)
        self.move(qr.topLeft())

    def copy_ip(self, url):
        clipboard = QApplication.clipboard()
        clipboard.setText(url)
        self.close()

# ---- PyQt5 Main Window ----
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("STTTVAR")
        self.setFixedSize(300, 200)
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.center_window()

        # Main widget and layout
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setAlignment(Qt.AlignCenter)
        self.layout.setSpacing(20)
        self.layout.setContentsMargins(30, 30, 30, 30)

        # Apply stylesheet
        self.setStyleSheet("""
            QMainWindow {
                background: transparent;
            }
            QWidget#centralWidget {
                background: transparent;
            }
            QPushButton {
                font-family: 'Inter', sans-serif;
                font-size: 16px;
                font-weight: 600;
                color: #ffffff;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #D65A51, stop:1 #BF4C43);
                border: none;
                border-radius: 10px;
                padding: 15px;
                min-height: 50px;
                box-shadow: 0 4px 15px rgba(191, 76, 67, 0.3);
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #BF4C43, stop:1 #D65A51);
                box-shadow: 0 6px 20px rgba(191, 76, 67, 0.4);
                transform: scale(1.05);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #A53C36, stop:1 #BF4C43);
                box-shadow: 0 2px 10px rgba(191, 76, 67, 0.2);
            }
        """)
        self.central_widget.setObjectName("centralWidget")

        # Show QR Button
        self.qr_button = QPushButton("Mostrar QR")
        self.qr_button.clicked.connect(self.generate_qr)
        self.layout.addWidget(self.qr_button)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        rect = QRectF(0, 0, self.width(), self.height())
        path.addRoundedRect(rect, 20, 20)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#404040"))
        painter.drawPath(path)
        painter.setPen(QPen(QColor("#BF4C43"), 4))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)

    def center_window(self):
        qr = self.frameGeometry()
        cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp)
        self.move(qr.topLeft())

    def generate_qr(self):
        ip = get_local_ip()
        url = f"http://{ip}:5000/"
        qr = qrcode.make(url, box_size=10, border=4)  # Adjusted for scannability
        qr_image = qr.convert("RGB")  # Use RGB to avoid alpha channel issues
        qr_dialog = QRDialog(qr_image, url)
        qr_dialog.exec_()

# ---- Iniciar hilos ----
threading.Thread(target=escuchar, daemon=True).start()
threading.Thread(target=lambda: app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True), daemon=True).start()

# ---- Iniciar aplicación PyQt5 ----
app_qt = QApplication(sys.argv)
window = MainWindow()
window.show()
sys.exit(app_qt.exec_())