import joblib

# 1. Importar as ferramentas
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 2. Preparar os dados
dados = [
    [150, 0], [160, 0], [170, 0], [140, 0], [180, 0],
    [200, 1], [210, 1], [220, 1], [230, 1], [190, 1],
    [120, 2], [110, 2], [130, 2], [100, 2], [125, 2]
]

frutas = [
    "Maçã", "Maçã", "Maçã", "Maçã", "Maçã",
    "Laranja", "Laranja", "Laranja", "Laranja", "Laranja",
    "Banana", "Banana", "Banana", "Banana", "Banana"
]

# Nomes das características
nomes_caracteristicas = ["Peso (g)", "Código da cor"]

# 3. Separar treinamento e teste
dados_treino, dados_teste, frutas_treino, frutas_teste = train_test_split(
    dados,
    frutas,
    test_size=0.4,
    random_state=42,
    stratify=frutas
)

# 4. Criar os modelos
arvore = DecisionTreeClassifier(random_state=42)

knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# 5. Treinar os modelos com os dados de treinamento
arvore.fit(dados_treino, frutas_treino)
knn.fit(dados_treino, frutas_treino)

# 6. Fazer previsões com os dados de teste
previsoes_arvore = arvore.predict(dados_teste)
previsoes_knn = knn.predict(dados_teste)

# 7. Calcular a precisão
precisao_arvore = accuracy_score(
    frutas_teste,
    previsoes_arvore
)

precisao_knn = accuracy_score(
    frutas_teste,
    previsoes_knn
)

# 8. Mostrar os resultados
print("Resultados da comparação")
print("----------------------")

print(f"Árvore de decisão: {precisao_arvore * 100:.2f}%")
print(f"KNN: {precisao_knn * 100:.2f}%")

# 9. Definir a ordem das categorias
categorias = ["Maçã", "Laranja", "Banana"]

# 10. Criar a matriz de confusão da árvore
matriz_arvore = confusion_matrix(
    frutas_teste,
    previsoes_arvore,
    labels=categorias
)

# 11. Criar a matriz de confusão do KNN
matriz_knn = confusion_matrix(
    frutas_teste,
    previsoes_knn,
    labels=categorias
)

# 12. Mostrar as matrizes
print("\nMatriz de confusão - Árvore de decisão:")
print(matriz_arvore)

print("\nMatriz de confusão - KNN:")
print(matriz_knn)

# 13. Gerar relatório da árvore
relatorio_arvore = classification_report(
    frutas_teste,
    previsoes_arvore,
    labels=categorias,
    zero_division=0
)

# 14. Gerar relatório do KNN
relatorio_knn = classification_report(
    frutas_teste,
    previsoes_knn,
    labels=categorias,
    zero_division=0
)

# 15. Mostrar os relatórios
print("\nRelatório - Árvore de decisão:")
print(relatorio_arvore)

print("\nRelatório - KNN:")
print(relatorio_knn)

# 16. Treinar a árvore novamente com todos os dados
arvore.fit(dados, frutas)

# 17. Salvar a árvore treinada
joblib.dump(arvore, "modelo_frutas.joblib")

print("Modelo salvo com sucesso!")

# 18. Mostrar as regras aprendidas
regras = export_text(
    arvore,
    feature_names=nomes_caracteristicas
)

print("\nRegras aprendidas pela árvore:")
print(regras)
