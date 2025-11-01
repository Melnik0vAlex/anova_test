import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy.stats import t


def plot_boxplot_with_means_and_median_outliers(df: pd.DataFrame, y_col: str, title: str = ""):
    """
    Построение boxplot с подписями средних значений, медиан и выбросов (outliers),
    а также доверительных интервалов (95% CI).
    """
    plt.figure(figsize=(6, 5))
    sns.set_theme(style="whitegrid", font_scale=1.1)

    # Основной boxplot без hue
    ax = sns.boxplot(
        x='Group',
        y=y_col,
        data=df,
        palette=['#89CFF0', '#90EE90'],
        width=0.55,
        fliersize=6,
        linewidth=1.2,
        boxprops=dict(alpha=0.5),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        medianprops=dict(color='black', linewidth=2),
        showfliers=True,
        hue='Group'
    )

    # добавляем точки (значения)
    sns.stripplot(
        x='Group', y=y_col, data=df,
        color='black',        # цвет точек
        size=5,               # размер точек
        alpha=0.6,            # прозрачность, чтобы точки не сливались
        jitter=0.15,          # разброс по оси X, чтобы точки не накладывались
        dodge=True            # если есть hue, сдвигает точки по группам
    )

    # Рассчитываем статистику по группам
    group_stats = df.groupby('Group')[y_col].agg(['mean', 'sem', 'median', 'count'])
    group_stats['ci95'] = group_stats.apply(
        lambda row: row['sem'] * t.ppf(0.975, df=row['count'] - 1) if row['count'] > 1 else 0,
        axis=1
    )

    ylim_min, ylim_max = ax.get_ylim()
    y_range = ylim_max - ylim_min

    # Добавляем средние с CI (красным цветом)
    for i, (group, row) in enumerate(group_stats.iterrows()):
        mean = row['mean']
        ci = row['ci95']
        ax.errorbar(i, mean, yerr=ci, fmt='o', color='red', capsize=5, lw=1.5)
        ax.text(i, mean + ci + 0.02 * y_range, f"ср.: {mean:.2f}",
                ha='center', color='red', fontsize=10)

    # Добавляем медианы (оранжевым цветом, чуть ниже среднего)
    for i, (group, row) in enumerate(group_stats.iterrows()):
        median = row['median']
        ax.text(i, median + 0.02 * y_range, f"мед.: {median:.2f}",
                ha='center', color='black', fontsize=10)

    # Добавляем подписи выбросов (fliers)
    # Извлекаем координаты выбросов (fliers) для каждой группы
    for i, group in enumerate(df['Group'].unique()):
        group_data = df[df['Group'] == group][y_col]
        # Выбросы — это точки вне "усов" (whiskers) boxplot
        q1 = group_data.quantile(0.25)
        q3 = group_data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outliers = group_data[(group_data < lower_bound) | (group_data > upper_bound)]

        for val in outliers:
            ax.text(i, val, f"{val:.1f}", ha='center', va='bottom', color='gray', fontsize=8, alpha=0.7)

    # Подписи осей и заголовок
    plt.xlabel("")
    plt.ylabel("Время бега (с)", fontsize=11)
    plt.title(title, fontsize=13)

    plt.tight_layout()
    plt.figtext(0.5, 0.05, f"Рис. 1. {title}", ha='center', va='top', fontsize=11)
    plt.subplots_adjust(bottom=0.15)
    plt.show()