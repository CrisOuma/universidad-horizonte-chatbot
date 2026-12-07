import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import UnidentifiedImageError
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

from preprocesamiento_texto import limpiar_texto

BASE = Path(__file__).resolve().parent


@st.cache_resource
def cargar_recursos():
    modelo_texto = joblib.load(BASE / "modelo_intenciones_svm.joblib")
    modelo_imagenes = load_model(BASE / "modelo_resnet50.keras", compile=False)
    clases = json.loads(
        (BASE / "clases_imagenes.json").read_text(encoding="utf-8")
    )
    preguntas = json.loads(
        (BASE / "preguntas_referencia.json").read_text(encoding="utf-8")
    )
    vectorizador = modelo_texto.named_steps["tfidf"]
    vectores_entrenamiento = vectorizador.transform(preguntas)
    return (
        modelo_texto, modelo_imagenes, clases,
        vectorizador, vectores_entrenamiento,
    )


respuestas_intenciones = {'inscripciones': 'Para conocer el proceso de inscripción en Universidad Horizonte, puedes consultar los requisitos, las fechas de admisión y los pasos para completar tu registro.', 'documentacion': 'Para realizar tu inscripción, generalmente necesitarás documentos de identificación y antecedentes académicos. Consulta la lista oficial de requisitos.', 'becas': 'Universidad Horizonte ofrece información sobre opciones de apoyo económico y becas. Puedes consultar los requisitos y las convocatorias disponibles.', 'pagos': 'Puedes consultar información sobre colegiaturas, fechas de pago y métodos de pago disponibles.', 'calendario': 'Puedes consultar el calendario académico para conocer fechas de inscripción, inicio de clases y periodos vacacionales.', 'servicios': 'Universidad Horizonte cuenta con espacios y servicios para estudiantes, como biblioteca, laboratorios de cómputo y cafetería.'}
respuestas_imagenes = {'biblioteca': 'La imagen parece mostrar una biblioteca. En Universidad Horizonte, este tipo de espacio está destinado a la consulta de materiales, la lectura y el estudio.', 'laboratorio': 'La imagen parece mostrar un laboratorio de cómputo. Este tipo de instalación permite realizar actividades académicas y prácticas relacionadas con tecnología.', 'cafeteria': 'La imagen parece mostrar una cafetería o comedor. Este tipo de espacio está destinado a la alimentación y convivencia de los estudiantes.'}
palabras_universitarias = {'colegiatura', 'clases', 'semestre', 'pago', 'documentacion', 'estudiantes', 'documentos', 'calendario', 'economico', 'academico', 'inscripciones', 'becas', 'computadoras', 'colegiaturas', 'requisitos', 'admision', 'universidad', 'inscribir', 'escolar', 'ingresar', 'laboratorio', 'apoyo', 'cafeteria', 'biblioteca', 'inscripcion', 'pagos', 'beca', 'vacaciones', 'servicios'}


def verificar_pregunta_mejorada(texto, umbral=0.40):

    texto_limpio = limpiar_texto(texto)

    palabras = set(texto_limpio.split())

    # Comprobar vocabulario universitario
    tiene_contexto = bool(
        palabras.intersection(palabras_universitarias)
    )

    # Comprobar similitud TF-IDF
    vector_pregunta = vectorizador.transform([texto])

    similitudes = cosine_similarity(
        vector_pregunta,
        vectores_entrenamiento
    )

    similitud_maxima = float(similitudes.max())

    reconocida = (
        tiene_contexto
        and similitud_maxima >= umbral
    )

    return reconocida, similitud_maxima

def chatbot_multimodal(texto=None, ruta_imagen=None):
    respuestas = []
    intencion = None

    # 1. Analizar el texto
    if texto and texto.strip():
        reconocida, _ = verificar_pregunta_mejorada(texto)

        if reconocida:
            intencion = modelo_texto.predict([texto])[0]
            respuestas.append(f"Intención detectada: {intencion}")
            respuestas.append(respuestas_intenciones[intencion])
        else:
            respuestas.append(
                "No pude relacionar tu pregunta con "
                "los temas que conozco de Universidad "
                "Horizonte. Puedo ayudarte con "
                "inscripciones, documentación, becas, "
                "pagos, calendario y servicios."
            )

    # 2. Analizar la imagen
    if ruta_imagen:
        imagen = load_img(ruta_imagen, target_size=(224, 224))
        datos = np.expand_dims(img_to_array(imagen), axis=0)

        probabilidades = modelo_imagenes.predict(datos, verbose=0)[0]
        indice = np.argmax(probabilidades)
        categoria = clases[indice]
        confianza = float(probabilidades[indice])

        if confianza < 0.60:
            respuestas.append(
                "No puedo identificar el espacio "
                "con suficiente claridad. "
                "¿Podrías compartir otra fotografía?"
            )
        else:
            # Relacionar la consulta de servicios con el espacio detectado.
            if intencion == "servicios":
                actividades = {
                    "biblioteca": "consultar materiales, leer y estudiar",
                    "cafeteria": "comer y convivir",
                    "laboratorio": "usar computadoras y realizar prácticas académicas",
                }
                lugares = {
                    "biblioteca": "la biblioteca",
                    "cafeteria": "la cafetería",
                    "laboratorio": "el laboratorio",
                }
                return (
                    f"La foto parece mostrar {lugares[categoria]} "
                    "de Universidad Horizonte. "
                    f"Ahí puedes {actividades[categoria]}."
                )

            respuestas.append(f"Espacio detectado: {categoria}")
            respuestas.append(respuestas_imagenes[categoria])

    # 3. Responder si no se recibió ninguna entrada
    if not respuestas:
        return (
            "¡Hola! Soy el asistente de Universidad "
            "Horizonte. Puedes escribirme una pregunta "
            "o compartir una fotografía."
        )

    return "\n\n".join(respuestas)


st.title("Asistente de Universidad Horizonte")

with st.form("consulta"):
    texto = st.text_input("Escribe tu pregunta")
    foto = st.file_uploader("Adjunta una foto", type=["jpg", "jpeg", "png"])
    enviar = st.form_submit_button("Consultar")

if enviar:
    if not texto.strip() and foto is None:
        st.warning("Escribe una pregunta o adjunta una foto.")
    elif foto is not None and foto.size > 4 * 1024 * 1024:
        st.warning("Elige una foto de hasta 4 MB.")
    else:
        try:
            with st.spinner("Analizando tu consulta…"):
                (
                    modelo_texto, modelo_imagenes, clases,
                    vectorizador, vectores_entrenamiento,
                ) = cargar_recursos()
                imagen = BytesIO(foto.getvalue()) if foto is not None else None
                respuesta = chatbot_multimodal(texto=texto, ruta_imagen=imagen)
        except (UnidentifiedImageError, OSError) as error:
            if isinstance(error, FileNotFoundError):
                st.error("Falta un archivo necesario para cargar los modelos.")
            else:
                st.error("No se pudo abrir la foto. Prueba con otro archivo.")
        else:
            st.write(respuesta)
