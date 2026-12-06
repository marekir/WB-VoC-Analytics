import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Настройка страницы веб-приложения
st.set_page_config(
    page_title="WB VoC Analytics — Система анализа отзывов",
    page_icon="📊",
    layout="wide"
)

# Функция очистки текста (идентична конвейеру обучения)
def clean_russian_text(text):
    text = str(text).lower()
    text = re.sub(r'[^а-яё\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Загрузка обученной модели и векторизатора
@st.cache_resource
def load_models():
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    model = joblib.load('sentiment_model.pkl')
    return vectorizer, model

# Загрузка базового датасета для дашборда
@st.cache_data
def load_data():
    df = pd.read_csv('filtered.csv')
    df['is_negative'] = (df['rating'] <= 2).astype(int)
    return df

vectorizer, model = load_models()
df = load_data()

# Боковая панель навигации
st.sidebar.title("🛍️ WB VoC Analytics")
st.sidebar.markdown("**Информационно-аналитическая система мониторинга потребительского опыта**")
page = st.sidebar.radio(
    "Выберите модуль системы:",
    ["1. Аналитический дашборд", "2. Диагностика отзыва (AI-анализ)", "3. Пакетная обработка выгрузки"]
)
st.sidebar.markdown("---")
st.sidebar.info("Эмпирическая база: Wildberries (27 248 отзывов)\nМодель: TF-IDF + CatBoost (ROC-AUC 0.933)")

# ==========================================
# МОДУЛЬ 1: АНАЛИТИЧЕСКИЙ ДАШБОРД
# ==========================================
if page == "1. Аналитический дашборд":
    st.title("📊 Мониторинг потребительского опыта (Wildberries)")
    st.markdown("Аналитика удовлетворенности покупателей и рисков возврата по товарным категориям РФ.")

    # Верхние KPI-метрики
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Всего отзывов в базе", f"{len(df):,}".replace(",", " "))
    col2.metric("Уникальных товаров", f"{df['product_id'].nunique():,}".replace(",", " "))
    col3.metric("Средний рейтинг", f"{df['rating'].mean():.2f} ⭐")
    col4.metric("Доля критического негатива", f"{df['is_negative'].mean()*100:.1f}%", delta="-требует контроля", delta_color="inverse")

    st.markdown("---")

    # Фильтр по категории
    categories = ["Все категории"] + sorted(df['category_label'].unique().tolist())
    selected_cat = st.selectbox("Фильтр по товарной категории:", categories)

    filtered_df = df if selected_cat == "Все категории" else df[df['category_label'] == selected_cat]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Распределение оценок покупателей")
        rating_counts = filtered_df['rating'].value_counts().sort_index()
        st.bar_chart(rating_counts, color="#6c5ce7")

    with c2:
        st.subheader("Сводка рисков по категориям")
        cat_table = df.groupby('category_label').agg(
            Отзывов=('review_id', 'count'),
            Ср_рейтинг=('rating', 'mean'),
            Негатив_проц=('is_negative', lambda x: round(x.mean()*100, 1))
        ).round(2).sort_values(by='Негатив_проц', ascending=False)
        st.dataframe(cat_table, use_container_width=True)

# ==========================================
# МОДУЛЬ 2: ДИАГНОСТИКА ОТЗЫВА В РЕАЛЬНОМ ВРЕМЕНИ
# ==========================================
elif page == "2. Диагностика отзыва (AI-анализ)":
    st.title("🔍 Интеллектуальный анализатор отзыва и скрытого негатива")
    st.markdown("Введите текст отзыва покупателя (включая поля «Достоинства» и «Недостатки») для мгновенной оценки риска.")

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        user_rating = st.slider("Оценка, которую поставил покупатель (звезд):", 1, 5, 5)
        user_pros = st.text_input("Поле «Достоинства» (необязательно):", placeholder="Например: быстрая доставка")
    with col_in2:
        user_category = st.selectbox("Категория товара:", sorted(df['category_label'].unique().tolist()))
        user_cons = st.text_input("Поле «Недостатки» (необязательно):", placeholder="Например: один наушник не заряжается")

    user_text = st.text_area(
        "Основной текст комментария:", 
        height=120,
        placeholder="Введите текст отзыва для проверки моделью..."
    )

    if st.button("🚀 Проанализировать отзыв", type="primary"):
        if not (user_text or user_pros or user_cons):
            st.warning("Пожалуйста, введите текст отзыва хотя бы в одно поле.")
        else:
            full_input = f"{user_text} достоинства {user_pros} недостатки {user_cons}"
            cleaned = clean_russian_text(full_input)
            vec = vectorizer.transform([cleaned])
            neg_prob = float(model.predict_proba(vec)[0][1])

            st.markdown("### Результаты диагностики:")
            m1, m2 = st.columns(2)
            m1.metric("Вероятность критического негатива (риск возврата)", f"{neg_prob*100:.1f}%")

            # Проверка на скрытый негатив
            if user_rating >= 4 and neg_prob > 0.70:
                m2.error("⚠️ ОБНАРУЖЕН СКРЫТЫЙ НЕГАТИВ (Rating Mismatch)!")
            elif neg_prob > 0.50:
                m2.error("🚨 ВЫСОКИЙ РИСК НЕГАТИВА / ЖАЛОБЫ")
            else:
                m2.success("✅ ПОЗИТИВНЫЙ / НЕЙТРАЛЬНЫЙ КЛИЕНТСКИЙ ОПЫТ")

            st.markdown("#### 💡 Рекомендация системы поддержки принятия решений (СППР):")
            if neg_prob > 0.70:
                st.warning(
                    "**Управленческое действие:** Приоритетная обработка отделом контроля качества. "
                    "Передать артикул на проверку партии товара. Направить клиенту шаблон извинений с инструкцией по возврату по браку."
                )
            elif neg_prob > 0.40:
                st.info(
                    "**Управленческое действие:** Умеренный риск. Рекомендуется вежливый ответ представителя бренда "
                    "с разъяснением правил эксплуатации товара."
                )
            else:
                st.success(
                    "**Управленческое действие:** Позитивный отклик. Поблагодарить покупателя за выбор бренда "
                    "и предложить сопутствующие товары из категории (Cross-sell)."
                )

# ==========================================
# МОДУЛЬ 3: ПАКЕТНАЯ ОБРАБОТКА ВЫГРУЗКИ
# ==========================================
elif page == "3. Пакетная обработка выгрузки":
    st.title("📂 Пакетный скоринг новых отзывов")
    st.markdown("Загрузите CSV-файл с новыми отзывами маркетплейса для автоматической расстановки приоритетов.")

    uploaded_file = st.file_uploader("Выберите CSV-файл (должен содержать столбец 'text')", type=['csv'])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        if 'text' in batch_df.columns:
            batch_df['cleaned'] = batch_df['text'].fillna('').apply(clean_russian_text)
            vecs = vectorizer.transform(batch_df['cleaned'])
            batch_df['Вероятность_негатива_%'] = (model.predict_proba(vecs)[:, 1] * 100).round(1)
            batch_df['Статус_риска'] = np.where(batch_df['Вероятность_негатива_%'] > 60, 'КРИТИЧЕСКИЙ', 'Норма')

            st.success(f"Обработано записей: {len(batch_df)}. Выявлено критических жалоб: {(batch_df['Статус_риска'] == 'КРИТИЧЕСКИЙ').sum()}")
            st.dataframe(batch_df[['text', 'Вероятность_негатива_%', 'Статус_риска']].head(20), use_container_width=True)
        else:
            st.error("В загруженном файле отсутствует столбец 'text'.")
