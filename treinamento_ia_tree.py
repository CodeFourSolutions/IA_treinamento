
# 1. Importar as ferramentas
from sklearn.model_selection import train_test_split #Essa função separa os dados em dois grupos: treinamento e teste.
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score #Essa função calcula a proporção de previsões corretas.
from sklearn.neighbors import KNeighborsClassifier

# 2. Preparar os dados
# Cada fruta: [peso em gramas, código da cor]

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

# 3. Separar os dados em treinamento e teste
dados_treino, dados_teste, frutas_treino, frutas_teste = train_test_split(
    dados,
    frutas,
    test_size=0.4, #Significa que reservamos 40% dos exemplos para teste.
    random_state=42, #Fixa a aleatoriedade da divisão
    stratify=frutas #Pede para manter a proporção das categorias na divisão
)

# 4. Criar e treinar o modelo
ia = DecisionTreeClassifier(random_state=42)
ia.fit(dados_treino, frutas_treino)

# 5. Fazer previsões usando os dados de teste
previsoes = ia.predict(dados_teste)

# 6. Comparar previsões com as respostas corretas
acertos = accuracy_score(frutas_teste, previsoes)

print("Frutas reais:     ", frutas_teste)
print("Previsões da IA:  ", previsoes)
print("Precisão no teste:", acertos * 100, "%")
