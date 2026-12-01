from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
LABELS = {
    'year': 'Год выпуска',
    'km_driven': 'Пробег, км',
    'mileage': 'Расход, км/л или км/кг',
    'engine': 'Объём двигателя, см³',
    'max_power': 'Мощность, л. с.',
    'seats': 'Количество мест',
    'fuel': 'Топливо',
    'seller_type': 'Тип продавца',
    'transmission': 'Коробка передач',
    'owner': 'Категория владельца',
}


@st.cache_resource
def load_model():
    with (ROOT / 'car_price_model.pickle').open('rb') as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'eda_data.csv'), pd.read_csv(ROOT / 'example_input.csv')


def predict_csv(upload, model, numeric_columns):
    frame = pd.read_csv(upload)
    missing_columns = set(model.feature_names_in_) - set(frame.columns)
    if missing_columns:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(sorted(missing_columns)))
    if frame.empty:
        raise ValueError('Добавьте в CSV хотя бы один автомобиль.')
    features = frame.loc[:, model.feature_names_in_].copy()
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors='raise').astype(float)
    if np.isinf(features[numeric_columns].to_numpy()).any():
        raise ValueError('Числовые признаки должны содержать конечные значения.')
    return frame.assign(predicted_price=model.predict(features))


st.set_page_config(page_title='Прогноз цены автомобиля', layout='wide')
st.title('Прогноз цены автомобиля')
model = load_model()
eda, examples = load_data()
prepare = model.named_steps['prepare']
_, _, continuous = prepare.transformers_[0]
_, category_pipeline, categorical = prepare.transformers_[1]
category_values = dict(zip(categorical, category_pipeline.named_steps['encode'].categories_))

predict_tab, eda_tab, weights_tab = st.tabs(['Прогноз', 'Анализ данных', 'Коэффициенты'])
with predict_tab:
    method = st.radio('Способ ввода', ['Форма', 'CSV'], horizontal=True)
    if method == 'Форма':
        with st.form('car_details'):
            columns = st.columns(2)
            values = {}
            for index, feature in enumerate(model.feature_names_in_):
                container = columns[index % len(columns)]
                default = examples.loc[0, feature]
                if feature in category_values:
                    options = category_values[feature].tolist()
                    selected = options.index(default) if default in options else 0
                    values[feature] = container.selectbox(LABELS[feature], options, index=selected)
                else:
                    value = float(default) if pd.notna(default) else 0.0
                    if feature in {'year', 'km_driven', 'engine'}:
                        values[feature] = container.number_input(
                            LABELS[feature], min_value=0, value=int(value)
                        )
                    else:
                        values[feature] = container.number_input(
                            LABELS[feature], min_value=0.0, value=value, format='%.2f'
                        )
            submitted = st.form_submit_button('Рассчитать цену')
        if submitted:
            prediction = model.predict(pd.DataFrame([values], columns=model.feature_names_in_))[0]
            st.metric('Прогноз цены продажи, ₹', f'{prediction:,.2f}'.replace(',', ' '))
    else:
        st.download_button(
            'Скачать пример CSV', (ROOT / 'example_input.csv').read_bytes(),
            file_name='example_input.csv', mime='text/csv',
        )
        st.caption('Числовые столбцы заполняйте без единиц измерения. Пустые значения обрабатывает пайплайн.')
        upload = st.file_uploader('Загрузить CSV', type='csv')
        if upload is not None:
            try:
                result = predict_csv(upload, model, [*continuous, 'seats'])
            except (ValueError, TypeError) as error:
                st.error(f'Не удалось обработать CSV. {error}')
            else:
                st.dataframe(result, hide_index=True)
                st.download_button(
                    'Скачать прогнозы', result.to_csv(index=False).encode('utf-8'),
                    file_name='predictions.csv', mime='text/csv',
                )

with eda_tab:
    st.subheader('Распределения в обучающей выборке')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    for axis, field, label in zip(
        axes, ['selling_price', 'year', 'km_driven'],
        ['Цена продажи, ₹', 'Год выпуска', 'Пробег, км'],
    ):
        axis.hist(eda[field], bins=30, color='#347d88')
        axis.set(xlabel=label, ylabel='Автомобили')
        axis.ticklabel_format(style='plain', axis='x')
    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Цена и мощность двигателя')
    st.scatter_chart(eda, x='max_power', y='selling_price', color='transmission')

with weights_tab:
    st.subheader('Коэффициенты Ridge')
    coefficients = pd.Series(model.named_steps['model'].coef_, index=prepare.get_feature_names_out())
    count = st.slider('Количество признаков', 1, len(coefficients), min(15, len(coefficients)))
    selected = coefficients.loc[coefficients.abs().nlargest(count).index].sort_values()
    fig, axis = plt.subplots(figsize=(9, max(3, count * 0.33)), layout='constrained')
    axis.barh(selected.index, selected, color=np.where(selected >= 0, '#347d88', '#be6244'))
    axis.axvline(0, color='#333333', linewidth=0.8)
    axis.set_xlabel('Изменение прогноза, ₹')
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        'Для числового признака коэффициент показывает изменение прогноза при сдвиге '
        'на одно стандартное отклонение. Для категории он показывает разницу относительно '
        'базовой категории. Остальные признаки фиксированы.'
    )
