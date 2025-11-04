import streamlit as st
import pandas as pd
from utils.preprocessing import procesar_titanic, procesar_student, procesar_iris

st.set_page_config(page_title="Procesamiento de Datasets - ML", layout="wide")

st.title("🧩 Procesamiento de Datasets en Machine Learning")
st.markdown("Aplicación desarrollada con **Streamlit**, **Pandas** y **Scikit-Learn**.")

opcion = st.sidebar.selectbox(
    "Seleccione un dataset para procesar:",
    ["Titanic", "Student Performance", "Iris"]
)

if opcion == "Titanic":
    st.header("🚢 Dataset Titanic")
    st.info("Predicción de supervivencia de pasajeros.")
    uploaded = st.file_uploader("Sube el archivo titanic.csv", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        procesar_titanic(df)

elif opcion == "Student Performance":
    st.header("🎓 Dataset Student Performance")
    st.info("Predicción de la nota final (G3).")
    uploaded = st.file_uploader("Sube el archivo student-mat.csv", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded, sep=';')  # CSVs de Kaggle suelen usar punto y coma
        except:
            df = pd.read_csv(uploaded)
        procesar_student(df)

else:
    st.header("🌸 Dataset Iris")
    st.info("Clasificación de especies de flores Iris.")
    procesar_iris()
