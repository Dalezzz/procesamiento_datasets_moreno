import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

def procesar_titanic(df):
    st.subheader("Exploración inicial")
    st.write(df.head())
    st.write(df.describe())

    # Limpieza
    df = df.drop(columns=["Name", "Ticket", "Cabin"], errors="ignore")
    df["Age"].fillna(df["Age"].mean(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    # Codificación
    le = LabelEncoder()
    df["Sex"] = le.fit_transform(df["Sex"])
    df["Embarked"] = le.fit_transform(df["Embarked"])

    # Estandarización
    scaler = StandardScaler()
    df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

    # División
    X = df.drop("Survived", axis=1)
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    st.subheader("Datos procesados")
    st.write(X.head())
    st.write(f"Shape entrenamiento: {X_train.shape}, prueba: {X_test.shape}")

def procesar_student(df):
    st.subheader("Exploración inicial")
    st.write(df.head())
    st.write(df.describe())

    # Convertir texto a número si es posible
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")

    # Limpieza
    df = df.drop_duplicates()
    df = df.dropna()

    # One-hot encoding
    cat_cols = df.select_dtypes(include=["object"]).columns
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Detección automática de numéricas
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    if not num_cols:
        st.error("No se encontraron columnas numéricas para normalizar, revisa el separador (usa ';' si es necesario).")
        st.stop()

    # Normalización
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # Buscar columna objetivo
    target_col = None
    for col in df.columns:
        if col.lower() == "g3":
            target_col = col
            break

    if target_col is None:
        st.error("No se encontró la columna objetivo 'G3' en el dataset.")
        st.stop()

    X = df.drop(target_col, axis=1)
    y = df[target_col]

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    st.subheader("Datos procesados")
    st.write(X.head())
    st.write(f"Shape entrenamiento: {X_train.shape}, prueba: {X_test.shape}")

    # Correlación
    cols_corr = [c for c in df.columns if c.lower() in ["g1", "g2", "g3"]]
    if len(cols_corr) >= 2:
        st.subheader("Correlación entre G1, G2 y G3")
        st.write(df[cols_corr].corr())



def procesar_iris():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["target"] = iris.target

    st.subheader("Datos originales")
    st.write(df.head())

    # Estandarización
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df.iloc[:, :-1]), columns=iris.feature_names)
    df_scaled["target"] = df["target"]

    # División
    X_train, X_test = train_test_split(df_scaled, test_size=0.3, random_state=42)
    st.write(f"Shape entrenamiento: {X_train.shape}, prueba: {X_test.shape}")

    # Gráfico
    plt.figure()
    for i, color in zip([0, 1, 2], ['red', 'green', 'blue']):
        subset = df_scaled[df_scaled["target"] == i]
        plt.scatter(subset.iloc[:, 0], subset.iloc[:, 2], label=iris.target_names[i], color=color)
    plt.xlabel("Sepal length (estandarizado)")
    plt.ylabel("Petal length (estandarizado)")
    plt.legend()
    st.pyplot(plt)
