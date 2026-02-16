import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Cargar las bases de datos simuladas
diabetes_df = pd.read_csv("base_diabetes.csv")
hipertension_df = pd.read_csv("base_hipertension.csv")

# ==========================
# 🩺 Modelo para Diabetes
# ==========================

# Variables predictoras y etiqueta
X_d = diabetes_df.drop(columns=["diabetes_diagnosticada"])
y_d = diabetes_df["diabetes_diagnosticada"]

# Dividir en datos de entrenamiento y prueba
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_d, y_d, test_size=0.2, random_state=42)

# Entrenar modelo
modelo_diabetes = RandomForestClassifier()
modelo_diabetes.fit(X_train_d, y_train_d)

# Guardar modelo entrenado
joblib.dump(modelo_diabetes, "modelo_diabetes.pkl")


# ================================
# ❤️ Modelo para Hipertensión
# ================================

# Variables predictoras y etiqueta
X_h = hipertension_df.drop(columns=["hipertension_diagnosticada"])
y_h = hipertension_df["hipertension_diagnosticada"]

# Dividir en datos de entrenamiento y prueba
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_h, y_h, test_size=0.2, random_state=42)

# Entrenar modelo
modelo_hipertension = RandomForestClassifier()
modelo_hipertension.fit(X_train_h, y_train_h)

# Guardar modelo entrenado
joblib.dump(modelo_hipertension, "modelo_hipertension.pkl")



#python Modelo_predictivo_salud.py

