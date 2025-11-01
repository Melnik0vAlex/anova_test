"""
Модуль для выявления выбросов в экспериментальных данных и их очистки.

"""

import numpy as np
import pandas as pd

def detect_outliers_sigma(data: list | np.ndarray, threshold: float = 3.0):
    """
    Определение выбросов по правилу трёх сигм.

    Параметры
    ----------
    data : list или np.ndarray
        Набор числовых данных.
    threshold : float
        Критерий отклонения (обычно 3σ, можно изменить на 2.5σ и т.п.)

    Возвращает
    ----------
    dict:
        {
            'lower_bound': нижняя граница,
            'upper_bound': верхняя граница,
            'outliers': значения-выбросы,
            'indices': индексы выбросов
        }
    """
    data = np.asarray(data, dtype=float)
    mean = np.mean(data)
    std = np.std(data, ddof=1)  # выборочное σ

    lower_bound = mean - threshold * std
    upper_bound = mean + threshold * std

    mask = (data < lower_bound) | (data > upper_bound)
    outliers = data[mask]
    indices = np.where(mask)[0]

    return {
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outliers': outliers.tolist(),
        'indices': indices.tolist()
    }


def detect_outliers_iqr(data: list | np.ndarray, factor: float = 1.5):
    """
    Определение выбросов по методу интерквартильного размаха (IQR, правило Тьюки).

    Параметры
    ----------
    data : list или np.ndarray
        Набор числовых данных.
    factor : float
        Множитель интервала (1.5 по умолчанию, 3.0 — для более жёсткого критерия).

    Возвращает
    ----------
    dict:
        {
            'Q1': первый квартиль,
            'Q3': третий квартиль,
            'IQR': интерквартильный размах,
            'lower_bound': нижняя граница,
            'upper_bound': верхняя граница,
            'outliers': значения-выбросы,
            'indices': индексы выбросов
        }
    """
    data = np.asarray(data, dtype=float)
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1

    lower_bound = q1 - factor * iqr
    upper_bound = q3 + factor * iqr

    mask = (data < lower_bound) | (data > upper_bound)
    outliers = data[mask]
    indices = np.where(mask)[0]

    return {
        'Q1': q1,
        'Q3': q3,
        'IQR': iqr,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outliers': outliers.tolist(),
        'indices': indices.tolist()
    }


def clean_data(data: dict, method: str = "iqr", factor: float = 1.5, threshold: float = 3.0) -> dict:
    """Очищает данные каждой группы от выбросов выбранным методом."""
    cleaned = {}
    for group, values in data.items():
        arr = np.asarray(values, dtype=float)

        if method == "iqr":
            result = detect_outliers_sigma(arr, threshold)
            print(f"\nИсключение выбросов по правилу Тьюки, фактор = {factor}")
        elif method == "sigmq":
            result = detect_outliers_iqr(arr, factor)
            print(f"\nИсключение выбросов по правилу {factor} сигм")
        else:
            raise ValueError("Метод должен быть 'iqr' или 'sigma'.")

        mask = np.ones_like(arr, dtype=bool)
        mask[result["indices"]] = False
        cleaned_values = arr[mask]

        print(f"Группа: '{group}'")
        print(f"Количество исходных наблюдений: {len(arr)}")
        print(f"Найдено выбросов: {len(result['outliers'])}")
        if result["outliers"]:
            print(f"Выбросы: {result['outliers']}")
        print(f"Очищено: {len(cleaned_values)} значений")
        print("---------------------------------------------")

        cleaned[group] = cleaned_values

    return cleaned


def make_dataframe(data: dict, variable_name: str = "RunTime_min") -> pd.DataFrame:
    """Преобразует словарь {'Group': [...]} в pandas.DataFrame."""
    records = []
    for group_name, values in data.items():
        for v in values:
            records.append({"Group": group_name, variable_name: float(v)})
    return pd.DataFrame(records)
