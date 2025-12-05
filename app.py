import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

with open('model_pipeline_numeric.pkl', 'rb') as f:
    saved = pickle.load(f)

model = saved['model']
scaler = saved['scaler']
feature_names = saved['feature_names']

st.title("Прогноз цены автомобиля")

tab1, tab2 = st.tabs(["Загрузка CSV", "Ручной ввод"])

with tab1:
    st.header("Загрузите CSV-файл с признаками")
    uploaded_file = st.file_uploader("Выберите CSV-файл", type="csv")
    
    if uploaded_file is not None:
        df_csv = pd.read_csv(uploaded_file)
        st.subheader("Первые 5 строк загруженных данных")
        st.write(df_csv.head())

        df_numeric = df_csv[feature_names].copy()

        st.subheader("Распределение признаков")
        fig, axes = plt.subplots(len(feature_names), 1, figsize=(6, 4*len(feature_names)))
        for i, col in enumerate(feature_names):
            sns.histplot(df_numeric[col], kde=True, ax=axes[i])
            axes[i].set_title(col)
        st.pyplot(fig)

        X_scaled = scaler.transform(df_numeric)
        y_pred = model.predict(X_scaled)
        df_csv["предсказанная_цена"] = y_pred
        st.subheader("Предсказанные цены")
        st.write(df_csv[feature_names + ["предсказанная_цена"]].head())

        st.subheader("Важность признаков")
        coeffs = model.coef_
        fig2, ax2 = plt.subplots()
        sns.barplot(x=feature_names, y=np.abs(coeffs), ax=ax2)
        ax2.set_title("Важность признаков (по модулю коэффициентов)")
        ax2.set_ylabel("Важность")
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
        st.pyplot(fig2)

with tab2:
    st.header("Ручной ввод признаков для предсказания")
    input_data = {}
    for col in feature_names:
        input_data[col] = [st.number_input(f"{col}", value=0.0)]

    input_df = pd.DataFrame(input_data)

    if st.button("Предсказать"):
        X_scaled = scaler.transform(input_df)
        y_pred = model.predict(X_scaled)
        st.write(f"Предсказанная цена: {y_pred[0]:.2f}")

        st.subheader("Важность признаков")
        coeffs = model.coef_
        fig3, ax3 = plt.subplots()
        sns.barplot(x=feature_names, y=np.abs(coeffs), ax=ax3)
        ax3.set_title("Важность признаков (по модулю коэффициентов)")
        ax3.set_ylabel("Важность")
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45)
        st.pyplot(fig3)
