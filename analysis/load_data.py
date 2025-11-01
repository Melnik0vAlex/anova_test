"""
Модуль загрузки исходных данных эксперимента по влиянию БАД
на работоспособность лабораторных животных.

Описание
--------
Данный модуль выполняет только ввод и базовую структуризацию данных.
Он должен:
1. Найти и считать все текстовые файлы (*.txt) в указанной директории.
2. Извлечь из каждого файла имя группы (из имени файла без расширения).
3. Считать числовые данные (например, время бега, скорость и т.д.) в виде списка.
4. Сформировать словарь вида:
       data = {
           'Control': [..числа..],
           'BAD': [..числа..],
           'GroupX': [..числа..]
       }

Формат входных файлов
---------------------
Каждый файл должен содержать один числовой показатель на строку, например:

    # Файл: Control.txt
    12.3
    11.7
    13.1
    12.5

    # Файл: BAD.txt
    10.8
    9.9
    10.5
    11.0

Использование
-------------
    from load_experiment_data import load_experiment_data

    data = load_experiment_data("./data/")
    print(data.keys())   # {'Control', 'BAD', ...}
    print(data['Control'])

Математическая часть
--------------------
На данном этапе не используется. Модуль ограничивается подготовкой данных
для дальнейшего статистического анализа.

"""

import os
from typing import Dict, List


def load_experiment_data(folder_path: str) -> Dict[str, List[float]]:
    """
    Загружает данные эксперимента из текстовых файлов в заданной директории.

    Параметры
    ---------
    folder_path : str
        Путь к директории, где находятся файлы с данными.
        Например: './data/' или 'C:\\Projects\\Experiment\\input\\'

    Возвращает
    ----------
    Dict[str, List[float]]
        Словарь: {имя_группы: [список значений]}
    """
    data = {}

    # Проверяем, существует ли директория
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Директория '{folder_path}' не найдена.")

    # Проходим по всем *.txt файлам
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".txt"):
            group_name = os.path.splitext(filename)[0]  # имя файла без .txt
            file_path = os.path.join(folder_path, filename)

            # Чтение строк и преобразование в float
            with open(file_path, "r", encoding="utf-8") as file:
                values = []
                for line in file:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue  # пропускаем пустые строки и комментарии
                    try:
                        value = float(line)
                        values.append(value)
                    except ValueError:
                        print(f"[!] Предупреждение: строка '{line}' "
                              f"в файле '{filename}' не является числом.")
                if not values:
                    print(f"[!] Файл '{filename}' пуст или содержит некорректные данные.")
                data[group_name] = values

    if not data:
        raise ValueError("Не найдено ни одного корректного текстового файла с данными.")

    return data
