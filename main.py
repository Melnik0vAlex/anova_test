import os
from analysis.load_data import load_experiment_data
from analysis.clean_data import clean_data, make_dataframe
from analysis.statistics import run_statistical_tests, descriptive_and_effect
from analysis.visualization import plot_boxplot_with_means_and_median_outliers


if __name__ == "__main__":
    folder = "./data"

    if not os.path.exists(folder):
        raise FileNotFoundError(f"Каталог '{folder}' не найден.")

    # 1. Загрузка данных
    experiment_data = load_experiment_data(folder)
    print("Загружены исходные данные:")
    for name, vals in experiment_data.items():
        print(f"{name:>10s} : {len(vals)} наблюдений")

    # 2. Очистка данных от выбросов
    cleaned_data = clean_data(experiment_data, method='iqr', factor=1.5, threshold=3)

    # 3. Формирование DataFrame
    df = make_dataframe(cleaned_data)

    # 4. Запуск статистического анализа
    run_statistical_tests(df)

    # 5. Расчёт описательной статистики и размера эффекта
    descriptive_and_effect(df)

    # 6. Визуализация
    plot_boxplot_with_means_and_median_outliers(df, y_col='RunTime_min', title="Распределение времени бега по группам")
