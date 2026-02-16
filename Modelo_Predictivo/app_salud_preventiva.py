# app_salud_preventiva.py
import streamlit as st
import pandas as pd
import joblib

# ------------- ESTILO PERSONALIZADO -------------
with open("custom_style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------- CONFIGURACIÓN DE PÁGINA -------------
st.set_page_config(page_title="Mi Chequeo Virtual",
                   layout="centered",
                   page_icon="🩺")

st.title("🫀 Mi Chequeo Virtual 🫀")
st.markdown("#### Evalúa tu riesgo de **diabetes** e **hipertensión** según tus hábitos y síntomas.")

# ------------- CARGA DE MODELOS -------------
modelo_diabetes     = joblib.load("modelo_diabetes.pkl")
modelo_hipertension = joblib.load("modelo_hipertension.pkl")

# ----------- FORMULARIO DE ENTRADA ------------
with st.form("formulario_salud"):
    st.markdown("### 📋 Información general: 📋")
    col1, col2 = st.columns(2)
    with col1:
        edad   = st.number_input("🎂 Edad (años)", min_value=18, max_value=100,
                                 value=None, placeholder="Ej: 30", key="edad")
        sexo   = st.selectbox("👤 Sexo", ["Selecciona...", "Femenino", "Masculino"],
                              key="sexo")
        peso   = st.number_input("🏋🏻‍♀️ Peso (kg)", min_value=30.0, max_value=200.0,
                                 value=None, placeholder="Ej: 70", key="peso")
    with col2:
        estatura = st.number_input("📏 Estatura (cm)", min_value=120.0, max_value=220.0,
                                   value=None, placeholder="Ej: 165", key="estatura")
        imc = round(peso / (estatura / 100) ** 2, 1) if peso and estatura else None
        st.metric("🧮 IMC calculado", imc if imc else "—")

    st.markdown("### 🚭 Hábitos de vida:")
    col1, col2 = st.columns(2)
    with col1:
        fumador   = st.selectbox("🚬 ¿Fuma actualmente?", ["Selecciona...", "No", "Sí"], key="fumador")
        alcohol   = st.selectbox("🍷 ¿Consume alcohol en exceso?", ["Selecciona...", "No", "Sí"], key="alcohol")
        ejercicio = st.selectbox("🏃‍♀️ ¿Hace ejercicio regularmente?", ["Selecciona...", "No", "Sí"], key="ejercicio")
        estres    = st.selectbox("😣 ¿Sufre estrés frecuentemente?", ["Selecciona...", "No", "Sí"], key="estres")
    with col2:
        alimentacion = st.selectbox("🥗 ¿Alimentación saludable?", ["Selecciona...", "Sí", "No"], key="alimentacion")
        frutas       = st.selectbox("🍎  ¿Consume frutas regularmente?", ["Selecciona...", "Sí", "No"], key="frutas")
        verduras     = st.selectbox("🥗 ¿Consume verduras regularmente?", ["Selecciona...", "Sí", "No"], key="verduras")
        sal          = st.selectbox("🧂 ¿Consume mucha sal en su dieta?", ["Selecciona...", "No", "Sí"], key="sal")

    st.markdown("### 🧬 Síntomas y antecedentes:")
    col1, col2 = st.columns(2)
    with col1:
        antecedentes   = st.selectbox("👨‍👩‍👧‍👦 ¿Antecedentes familiares?", ["Selecciona...", "No", "Sí"], key="antecedentes")
        sed            = st.selectbox("💧 ¿Sed constante?", ["Selecciona...", "No", "Sí"], key="sed")
        orina          = st.selectbox("🚽 ¿Orina frecuente?", ["Selecciona...", "No", "Sí"], key="orina")
        vision_borrosa = st.selectbox("👓 ¿Visión borrosa?", ["Selecciona...", "No", "Sí"], key="vision_borrosa")
    with col2:
        renales       = st.selectbox("🩺 ¿Problemas renales?", ["Selecciona...", "No", "Sí"], key="renales")
        mareos        = st.selectbox("💫 ¿Mareos frecuentes?", ["Selecciona...", "No", "Sí"], key="mareos")
        dolor_cabeza  = st.selectbox("🤕 ¿Dolores de cabeza frecuentes?", ["Selecciona...", "No", "Sí"], key="dolor_cabeza")

    submitted = st.form_submit_button("🔍 Realizar Predicción")

# ---------- FUNCIONES AUXILIARES ----------
def campos_completos():
    selects = ["sexo", "fumador", "alcohol", "ejercicio", "estres",
               "alimentacion", "frutas", "verduras", "sal",
               "antecedentes", "sed", "orina", "vision_borrosa",
               "renales", "mareos", "dolor_cabeza"]
    return (
        None not in (st.session_state.edad, st.session_state.peso, st.session_state.estatura)
        and all(st.session_state[s] != "Selecciona..." for s in selects)
    )

def limpiar_estado():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.experimental_rerun()

# --------------- PREDICCIÓN -----------------
if submitted and campos_completos():
    # Datos para el modelo de diabetes
    datos_diabetes = pd.DataFrame([{
        "edad": st.session_state.edad,
        "sexo": 1 if st.session_state.sexo == "Masculino" else 0,
        "fumador": 1 if st.session_state.fumador == "Sí" else 0,
        "alcohol": 1 if st.session_state.alcohol == "Sí" else 0,
        "ejercicio": 1 if st.session_state.ejercicio == "Sí" else 0,
        "alimentacion_saludable": 1 if st.session_state.alimentacion == "Sí" else 0,
        "peso": st.session_state.peso,
        "estatura": st.session_state.estatura,
        "estres": 1 if st.session_state.estres == "Sí" else 0,
        "frutas": 1 if st.session_state.frutas == "Sí" else 0,
        "verduras": 1 if st.session_state.verduras == "Sí" else 0,
        "antecedentes_familia": 1 if st.session_state.antecedentes == "Sí" else 0,
        "sed_constante": 1 if st.session_state.sed == "Sí" else 0,
        "orina_frecuente": 1 if st.session_state.orina == "Sí" else 0,
        "vision_borrosa": 1 if st.session_state.vision_borrosa == "Sí" else 0,
        "IMC": imc
    }])

    # Datos para el modelo de hipertensión
    datos_hiper = pd.DataFrame([{
        "edad": st.session_state.edad,
        "sexo": 1 if st.session_state.sexo == "Masculino" else 0,
        "fumador": 1 if st.session_state.fumador == "Sí" else 0,
        "alcohol": 1 if st.session_state.alcohol == "Sí" else 0,
        "ejercicio": 1 if st.session_state.ejercicio == "Sí" else 0,
        "alimentacion_saludable": 1 if st.session_state.alimentacion == "Sí" else 0,
        "peso": st.session_state.peso,
        "estatura": st.session_state.estatura,
        "estres": 1 if st.session_state.estres == "Sí" else 0,
        "sal_dieta": 1 if st.session_state.sal == "Sí" else 0,
        "antecedentes_familia": 1 if st.session_state.antecedentes == "Sí" else 0,
        "problemas_renales": 1 if st.session_state.renales == "Sí" else 0,
        "dolor_cabeza_frecuente": 1 if st.session_state.dolor_cabeza == "Sí" else 0,
        "mareos": 1 if st.session_state.mareos == "Sí" else 0,
        "vision_borrosa": 1 if st.session_state.vision_borrosa == "Sí" else 0,
        "IMC": imc
    }])

    # Predicciones
    pred_diabetes = modelo_diabetes.predict(datos_diabetes)[0]
    prob_hiper    = modelo_hipertension.predict_proba(datos_hiper)[0][1]
    pred_hiper    = 1 if prob_hiper > 0.5 else 0

    # ----------- RESULTADOS -----------
    st.markdown("## 🩺 Resultado del Chequeo")

    # Animaciones
    if pred_diabetes or pred_hiper:
        st.snow()      # ❄️ Algún riesgo
    else:
        st.balloons()  # 🎈 Todo bien

    # Mensaje DIABETES
    if pred_diabetes:
        st.warning("🔸 Riesgo de **diabetes** detectado.")
    else:
        st.success("✅ Sin riesgo significativo de **diabetes**.")

    # Mensaje HIPERTENSIÓN
    if pred_hiper:
        st.warning("🔸 Riesgo de **hipertensión** detectado.")
    else:
        st.success("✅ Sin riesgo significativo de **hipertensión**.")

    # Recomendaciones
    st.markdown("### 🤖 Recomendaciones del Asistente Médico:")
    if pred_diabetes and pred_hiper:
        st.info("Chequeos frecuentes, dieta baja en sal y azúcar, ejercicio diario, manejo de estrés. 👩‍⚕️")
    elif pred_diabetes:
        st.info("Reduce azúcares, aumenta fibra y verduras, realiza ejercicio diario. 👩‍⚕️")
    elif pred_hiper:
        st.info("Reduce sal y ultraprocesados, mantén actividad física regular. 👩‍⚕️")
    else:
        st.info("🎉 ¡Estás en buen estado de salud! Sigue cuidando tus hábitos.")

    # Contacto
    if pred_diabetes or pred_hiper:
        st.markdown("[💬 Contactar especialista por WhatsApp]"
                    "(https://wa.me/573104734311?text=Hola%2C+necesito+ayuda+con+mi+chequeo+virtual)",
                    unsafe_allow_html=True)

    # Botón para iniciar nuevo chequeo
    if st.button("🔄 Hacer nuevo chequeo"):
        limpiar_estado()

# ----------- VALIDACIÓN FALLIDA ------------
elif submitted:
    st.error("⚠️ Por favor, completa todos los campos antes de continuar.")
