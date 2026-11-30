import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


# 1. CARGA DE DATOS
df = pd.read_csv("results/matriz_caracteristicas.csv")
X = df.drop(columns=["Archivo", "Clase"])
y = df["Clase"]
feature_names = X.columns.tolist()

os.makedirs("results", exist_ok=True)

# FASE 3: SELECCIÓN DE CARACTERÍSTICAS
print("\n================ FASE 3: SELECCIÓN DE CARACTERÍSTICAS ================")

# Método 1: ANOVA F-score
anova = SelectKBest(score_func=f_classif, k="all")
anova.fit(X, y)
df_anova = pd.DataFrame({
    "Caracteristica": feature_names,
    "ANOVA_F": np.round(anova.scores_, 2),
    "p_value": anova.pvalues_
}).sort_values(by="ANOVA_F", ascending=False)

# Método 2: Random Forest Importance
rf_sel = RandomForestClassifier(n_estimators=200, random_state=42)
rf_sel.fit(X, y)
df_rf = pd.DataFrame({
    "Caracteristica": feature_names,
    "RF_Importancia": np.round(rf_sel.feature_importances_, 4)
}).sort_values(by="RF_Importancia", ascending=False)

df_ranking = pd.merge(df_anova, df_rf, on="Caracteristica")
df_ranking.to_csv("results/fase3_ranking_caracteristicas.csv", index=False)
print("\nRanking de Atributos (ANOVA vs Random Forest):")
print(df_ranking[["Caracteristica", "ANOVA_F", "RF_Importancia"]].to_string(index=False))

# Matriz de correlación (> 0.90)
corr_matrix = X.corr().abs()
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=0, vmax=1)
plt.title("Matriz de Correlación entre Características")
plt.tight_layout()
plt.savefig("results/fase3_correlacion.png", dpi=300)
plt.close()

upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
redundantes = [col for col in upper.columns if any(upper[col] > 0.90)]
print(f"\nCaracterísticas redundantes eliminadas (r > 0.90): {redundantes}")

candidatas = [f for f in df_ranking["Caracteristica"] if f not in redundantes]
selected_features = candidatas[:7]
print(f"Conjunto final seleccionado (7 atributos): {selected_features}")

# FASE 4: ENTRENAMIENTO Y EVALUACIÓN
print("\n================ FASE 4: MODELOS DE CLASIFICACIÓN ================")

X_sel = X[selected_features]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

modelos = {
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42)),
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Árbol de Decisión": DecisionTreeClassifier(max_depth=5, random_state=42)
}

scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
resultados_modelos = []

for nombre, clf in modelos.items():
    scores_all = cross_validate(clf, X, y, cv=cv, scoring=scoring)
    scores_sel = cross_validate(clf, X_sel, y, cv=cv, scoring=scoring)
    
    resultados_modelos.append({
        "Modelo": nombre,
        "Acc_12_attrs (%)": round(scores_all["test_accuracy"].mean() * 100, 2),
        "Acc_7_attrs (%)": round(scores_sel["test_accuracy"].mean() * 100, 2),
        "F1_score": round(scores_sel["test_f1_macro"].mean(), 3),
        "Precision": round(scores_sel["test_precision_macro"].mean(), 3),
        "Recall": round(scores_sel["test_recall_macro"].mean(), 3)
    })

df_resultados = pd.DataFrame(resultados_modelos)
df_resultados.to_csv("results/fase4_comparativa_modelos.csv", index=False)
print("\nTabla Comparativa de Modelos:")
print(df_resultados.to_string(index=False))

# Matriz de confusión del mejor modelo
mejor_nombre = df_resultados.sort_values(by="F1_score", ascending=False).iloc[0]["Modelo"]
mejor_clf = modelos[mejor_nombre]

y_pred = cross_val_predict(mejor_clf, X_sel, y, cv=cv)
clases_ordenadas = sorted(y.unique())
cm = confusion_matrix(y, y_pred, labels=clases_ordenadas)

plt.figure(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=clases_ordenadas, yticklabels=clases_ordenadas)
plt.title(f"Matriz de Confusión - {mejor_nombre}\n(Accuracy: {accuracy_score(y, y_pred)*100:.1f}%)")
plt.xlabel("Predicción del Modelo")
plt.ylabel("Actividad Real")
plt.tight_layout()
plt.savefig("results/fase4_matriz_confusion.png", dpi=300)
plt.close()

print(f"\nMejor modelo: {mejor_nombre}")
print("¡Todo listo! Revisa la carpeta 'results/' para ver tus tablas y gráficas.")
