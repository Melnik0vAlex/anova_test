from typing import Dict, Any
import pandas as pd
from scipy import stats
from scipy.stats import t
import numpy as np


# ------------------------------------------------------------
# Вспомогательные функции
# ------------------------------------------------------------

def cohen_d(x, y):
    """Расчёт размера эффекта (Cohen's d)."""
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return (x.mean() - y.mean()) / pooled_std


def interpret_effect(value, scale="eta2"):
    """Интерпретация размера эффекта."""
    if scale == "eta2":
        bounds = [0.01, 0.06, 0.14]
    else:  # для Cohen's d и rank-biserial
        bounds = [0.2, 0.5, 0.8]

    if abs(value) < bounds[0]:
        return "очень слабый эффект"
    elif abs(value) < bounds[1]:
        return "умеренный эффект"
    elif abs(value) < bounds[2]:
        return "выраженный эффект"
    else:
        return "сильный эффект"


def interpret_rank_biserial(r_rb, g1, g2):
    """Интерпретация ранговой бисериальной корреляции."""
    interp = interpret_effect(r_rb, scale="cohen")
    print(f"Rank-biserial (для Манна–Уитни): {r_rb:.3f} → {interp}")
    if r_rb > 0:
        print(f"Значения в группе {g1} больше, чем в {g2}")
    elif r_rb < 0:
        print(f"Значения в группе {g2} больше, чем в {g1}")
    else:
        print("Различий между группами не выявлено.")


def normality_and_homoscedasticity(df: pd.DataFrame, variable: str = "RunTime_min"):
    """Проверка нормальности (Shapiro–Wilk) и равенства дисперсий (Levene)."""
    print("\n========================================")
    print("Проверка нормальности (Shapiro–Wilk)")
    print("========================================")

    p_values = []
    group_data = []

    for group, values in df.groupby("Group")[variable]:
        stat = stats.shapiro(values)
        p_values.append(stat.pvalue)
        group_data.append(values)
        print(f"{group:>15s}: p = {stat.pvalue:.4f}")

    normal = all(p > 0.05 for p in p_values)
    if normal:
        print("✅ Все распределения не отличаются от нормального (p > 0.05).")
    else:
        print("⚠️  В одной или нескольких группах распределение отклоняется от нормального (p ≤ 0.05).")

    levene_test = stats.levene(*group_data)
    print("\nПроверка равенства дисперсий (Levene):")
    print(f"    W = {levene_test.statistic:.3f}, p = {levene_test.pvalue:.4f}")

    equal_var = levene_test.pvalue > 0.05
    if equal_var:
        print("✅ Дисперсии статистически равны (p > 0.05).")
    else:
        print("⚠️  Дисперсии различаются (p ≤ 0.05).")

    return normal, equal_var, group_data



# ------------------------------------------------------------
# Основная функция статистических тестов
# ------------------------------------------------------------

def run_statistical_tests(df: pd.DataFrame, variable: str = "RunTime_min") -> Dict[str, Any]:
    """
    Выполняет статистические тесты для сравнения двух групп:
    t-тест, U-тест Манна–Уитни, ANOVA и при наличии более 2 групп — Краскел–Уоллис.
    Возвращает словарь с результатами тестов.
    """
    normal, equal_var, group_data = normality_and_homoscedasticity(df, variable)

    print("\n========================================")
    print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ ГРУПП")
    print("========================================")

    groups = df["Group"].unique()
    g1, g2 = groups[:2]  # первые две группы (обычно их 2)
    x, y = group_data[:2]

    results = {}

    # t-тест для независимых выборок
    res_t_test = stats.ttest_ind(x, y, equal_var=True)
    results['t_test'] = res_t_test
    print(f"\nТест: t-тест для независимых выборок")
    print(f"t = {res_t_test.statistic:.3f}, p = {res_t_test.pvalue:.6f}")
    if res_t_test.pvalue < 0.05:
        print(f"✅ Различия между {g1} и {g2} статистически значимы (p < 0.05).")
    else:
        print(f"❌ Различия между {g1} и {g2} незначимы (p ≥ 0.05).")

    # U-тест Манна–Уитни
    res_u_test = stats.mannwhitneyu(x, y, alternative="two-sided")
    results['mannwhitney'] = res_u_test
    print(f"\nТест: U-тест Mann–Whitney")
    print(f"U = {res_u_test.statistic:.3f}, p = {res_u_test.pvalue:.6f}")
    if res_u_test.pvalue < 0.05:
        print(f"✅ Различия между {g1} и {g2} статистически значимы (p < 0.05).")
    else:
        print(f"❌ Различия между {g1} и {g2} незначимы (p ≥ 0.05).")

    # однофакторный дисперсионный анализ (ANOVA)
    res_anova = stats.f_oneway(*group_data)
    results['anova'] = res_anova
    print(f"\nТест: однофакторный дисперсионный анализ (ANOVA)")
    print(f"F = {res_anova.statistic:.3f}, p = {res_anova.pvalue:.6f}")
    if res_anova.pvalue < 0.05:
        print(f"✅ Различия между {g1} и {g2} статистически значимы (p < 0.05).")
    else:
        print(f"❌ Различия между {g1} и {g2} незначимы (p ≥ 0.05).")

    # Краскел–Уоллис применяем только если групп больше 2
    if len(groups) > 2:
        res_kruskal = stats.kruskal(*group_data)
        results['kruskal'] = res_kruskal
        print(f"\nТест: непараметрический критерий Краскела–Уоллиса")
        print(f"H = {res_kruskal.statistic:.3f}, p = {res_kruskal.pvalue:.6f}")
        if res_kruskal.pvalue < 0.05:
            print(f"✅ Различия между группами статистически значимы (p < 0.05).")
        else:
            print(f"❌ Различия между группами незначимы (p ≥ 0.05).")
    else:
        results['kruskal'] = None

    return results


# ------------------------------------------------------------
# Функция описательной статистики и размера эффекта
# ------------------------------------------------------------
def descriptive_and_effect(
    df: pd.DataFrame,
    variable: str = "RunTime_min",
    ttest_res=None,
    mannwhitney_res=None,
    kruskal_res=None
):
    """
    Расчёт описательной статистики и размера эффекта с учётом результатов тестов.

    Параметры:
    - df: DataFrame с данными.
    - variable: имя столбца с числовыми данными.
    - ttest_res: результат t-теста (scipy.stats.Ttest_indResult) или None.
    - mannwhitney_res: результат U-теста Манна–Уитни (scipy.stats.MannwhitneyuResult) или None.
    - kruskal_res: результат теста Краскела–Уоллиса (scipy.stats.KruskalResult) или None.
    """

    desc = df.groupby("Group")[variable].agg(["count", "mean", "std", "sem"])
    desc.rename(columns={
        "count": "N",
        "mean": "Среднее",
        "std": "Ст. отклонение",
        "sem": "Ст. ошибка среднего"
    }, inplace=True)

    # 95% доверительные интервалы
    for g in desc.index:
        n = desc.loc[g, "N"]
        sem = desc.loc[g, "Ст. ошибка среднего"]
        t_val = t.ppf(0.975, n - 1)
        ci = sem * t_val
        desc.loc[g, "95% CI мин"] = desc.loc[g, "Среднее"] - ci
        desc.loc[g, "95% CI макс"] = desc.loc[g, "Среднее"] + ci

    print("\n---------------------------------------------")
    print("ОПИСАТЕЛЬНАЯ СТАТИСТИКА:")
    print("---------------------------------------------")
    print(desc.round(3))

    # -------------------
    # η² для ANOVA
    # -------------------
    ss_between = sum(len(g) * (g.mean() - df[variable].mean()) ** 2
                     for _, g in df.groupby("Group")[variable])
    ss_total = sum((df[variable] - df[variable].mean()) ** 2)
    eta2 = ss_between / ss_total
    print(f"\nРазмер эффекта (η² для ANOVA): {eta2:.3f} → {interpret_effect(eta2, 'eta2')}")

    # -------------------
    # Эффекты для 2 групп
    # -------------------
    if df["Group"].nunique() == 2:
        g1, g2 = df["Group"].unique()
        x, y = [df[df["Group"] == g][variable] for g in (g1, g2)]

        # Cohen's d рассчитываем только если есть результат t-теста
        if ttest_res is not None:
            d = cohen_d(x, y)
            print(f"Cohen's d: {d:.3f} → {interpret_effect(d, 'cohen')}")

        # Rank-biserial для U-теста, если есть результат
        if mannwhitney_res is not None:
            u_stat = mannwhitney_res.statistic
            n1, n2 = len(x), len(y)
            r_rb = 1 - (2 * u_stat) / (n1 * n2)
            interpret_rank_biserial(r_rb, g1, g2)

    # -------------------
    # Эффект для Kruskal–Wallis, если групп > 2 и есть результат
    # -------------------
    else:
        if kruskal_res is not None:
            H = kruskal_res.statistic
            N = len(df)
            k = df["Group"].nunique()
            eta2_kw = (H - k + 1) / (N - k)
            print(f"Размер эффекта (η² для Краскела–Уоллиса): {eta2_kw:.3f} → {interpret_effect(eta2_kw, 'eta2')}")