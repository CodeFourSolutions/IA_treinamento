Projeto de IA do Zero: Classificador de Frutas
Guia de estudo passo a passo --- Python, scikit-learn, Árvore de
Decisão e KNN

Este documento reúne o que construímos no projeto de classificação de
frutas, desde a preparação do ambiente Linux até treinar, avaliar,
salvar e usar um modelo de aprendizado de máquina.
O objetivo é aprender os conceitos. Leia cada etapa, execute os
comandos e experimente modificar os dados. Os resultados deste projeto
são didáticos: os exemplos são pequenos e artificiais, não representam
um sistema confiável para identificar frutas reais.

1. O que vamos construir
Um programa que recebe duas características de uma fruta:
1. Peso, em gramas.
2. Código da cor, definido no nosso conjunto de exemplos.
A IA tenta prever uma das classes:
- Maçã
- Laranja
- Banana
No projeto usamos dois algoritmos:
- Árvore de Decisão: aprende regras de divisão, por exemplo, "se o
  peso for menor ou igual a determinado valor...".
- KNN (K-Nearest Neighbors): compara um exemplo novo com os
  exemplos conhecidos mais próximos.
Também aprendemos a avaliar os modelos, guardar o modelo treinado num
arquivo e carregá-lo noutro programa.
2. O que é necessário
Requisitos
- Um computador com Linux.
- Python 3.
- Terminal.
- Editor de código, como VS Code.
- Conexão com a internet para instalar as bibliotecas.
Neste projeto usamos Python 3.14 e scikit-learn. As versões podem variar
conforme o computador.
Conceitos importantes
  Termo                               Significado
  Dado / exemplo                      Um registro usado pelo modelo

  Característica (feature)            Informação que descreve o exemplo,
como peso ou cor

  Classe / rótulo (label)             A resposta correta, como "Maçã"

  Treinamento                         Processo em que o algoritmo aprende
padrões a partir dos exemplos

  Teste                               Exemplos separados para verificar o
desempenho

  Previsão                            Resposta produzida pelo modelo para
um novo exemplo
Modelo                              O resultado do treinamento, que
pode ser usado para prever
3. Criar a pasta do projeto
Abra o terminal e execute:
mkdir -p ~/Projetos/Projetos_de_IA
cd ~/Projetos/Projetos_de_IA
Explicação
- mkdir cria uma pasta.
- -p cria também as pastas anteriores que forem necessárias.
- ~ representa a pasta pessoal do usuário.
- cd entra na pasta indicada.
Confira onde está:
pwd
O caminho deverá terminar com:
Projetos/Projetos_de_IA
4. Criar e ativar o ambiente virtual
Crie o ambiente:
python3 -m venv .venv
Ative-o:
source .venv/bin/activate
Quando estiver ativo, o terminal costuma mostrar (.venv) no início da
linha.
Por que usar um ambiente virtual?
O ambiente virtual mantém as bibliotecas deste projeto separadas de
outros projetos Python do computador. Isso ajuda a evitar conflitos
entre versões.

Para sair do ambiente virtual:
deactivate
Para voltar a ativá-lo, estando na pasta do projeto:
source .venv/bin/activate
5. Instalar as bibliotecas
Com o ambiente virtual ativado, execute:
python -m pip install --upgrade pip
python -m pip install scikit-learn joblib
Verifique se o scikit-learn foi instalado:
python -c "import sklearn; print(sklearn.__version__)"
Para que servem?
- scikit-learn: biblioteca com algoritmos de aprendizado de máquina.
- joblib: ferramenta usada para salvar e carregar o modelo treinado.
6. Entender os dados
No nosso projeto, cada fruta é representada por uma lista com dois
valores:
[ peso_em_gramas, codigo_da_cor ]
Exemplo:
[150, 0]
Significa: fruta com peso de 150 gramas e código de cor 0.

Os códigos usados neste projeto didático são:
Código Cor ilustrativa

     0 Vermelho
     1 Laranja
     2 Amarelo
Atenção: esses códigos são apenas números que escolhemos para o
exercício. O modelo não entende as cores por si só. Ele aprende relações
entre os números e os rótulos que fornecemos.
Dados e rótulos
A variável dados contém as características. A variável frutas contém
as respostas corretas, chamadas de rótulos.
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
As listas precisam estar alinhadas: dados[0] corresponde a
frutas[0], dados[1] corresponde a frutas[1] e assim por diante.
7. Separar os dados em treinamento e teste
A ideia é não avaliar o modelo apenas com os mesmos exemplos que ele
usou para aprender.
from sklearn.model_selection import train_test_split

dados_treino, dados_teste, frutas_treino, frutas_teste = train_test_split(
    dados,
    frutas,
    test_size=0.4,
    random_state=42,
    stratify=frutas
)
Explicação dos parâmetros
- test_size=0.4: reserva 40% dos exemplos para teste; os outros 60%
  ficam para treinamento.
- random_state=42: torna a separação reproduzível, ou seja, tende a
  produzir a mesma divisão em execuções futuras.
- stratify=frutas: tenta manter a proporção das classes na
  separação.
Com 15 exemplos, 40% são 6 exemplos de teste e 9 de treinamento.
8. Treinar e comparar os modelos
Crie o arquivo comparar_modelos.py e coloque o código completo
abaixo.
import joblib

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

# 1. Preparar os dados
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

nomes_caracteristicas = ["Peso (g)", "Código da cor"]

# 2. Separar treinamento e teste
dados_treino, dados_teste, frutas_treino, frutas_teste = train_test_split(
    dados,
    frutas,
    test_size=0.4,
    random_state=42,
    stratify=frutas
)

# 3. Criar os modelos
arvore = DecisionTreeClassifier(random_state=42)

knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# 4. Treinar usando somente os dados de treinamento
arvore.fit(dados_treino, frutas_treino)
knn.fit(dados_treino, frutas_treino)

# 5. Prever os rótulos dos exemplos de teste
previsoes_arvore = arvore.predict(dados_teste)
previsoes_knn = knn.predict(dados_teste)

# 6. Calcular a acurácia
precisao_arvore = accuracy_score(frutas_teste, previsoes_arvore)
precisao_knn = accuracy_score(frutas_teste, previsoes_knn)

print("Resultados da comparação")
print("----------------------")
print(f"Árvore de decisão: {precisao_arvore * 100:.2f}%")
print(f"KNN: {precisao_knn * 100:.2f}%")

# 7. Definir a ordem das classes
categorias = ["Maçã", "Laranja", "Banana"]

# 8. Matrizes de confusão
matriz_arvore = confusion_matrix(
    frutas_teste,
    previsoes_arvore,
    labels=categorias
)

matriz_knn = confusion_matrix(
    frutas_teste,
    previsoes_knn,
    labels=categorias
)

print("\\nMatriz de confusão - Árvore de decisão:")
print(matriz_arvore)

print("\\nMatriz de confusão - KNN:")
print(matriz_knn)

# 9. Relatórios de classificação
relatorio_arvore = classification_report(
    frutas_teste,
    previsoes_arvore,
    labels=categorias,
    zero_division=0
)

relatorio_knn = classification_report(
    frutas_teste,
    previsoes_knn,
    labels=categorias,
    zero_division=0
)

print("\\nRelatório - Árvore de decisão:")
print(relatorio_arvore)

print("\\nRelatório - KNN:")
print(relatorio_knn)

# 10. Treinar a árvore com todos os exemplos disponíveis
# (depois da avaliação)
arvore.fit(dados, frutas)

# 11. Salvar a árvore treinada
joblib.dump(arvore, "modelo_frutas.joblib")
print("Modelo salvo com sucesso!")

# 12. Mostrar as regras aprendidas
regras = export_text(
    arvore,
    feature_names=nomes_caracteristicas
)

print("\\nRegras aprendidas pela árvore:")
print(regras)
Explicação dos conceitos do código
Árvore de Decisão
arvore = DecisionTreeClassifier(random_state=42)
Cria um classificador que aprende divisões nos dados. As divisões podem
formar regras como "Peso (g) <= 135".
KNN
KNeighborsClassifier(n_neighbors=3)
KNN significa K-Nearest Neighbors, ou "K vizinhos mais próximos". Com
n_neighbors=3, o modelo considera os três exemplos mais próximos para
decidir a classe.
Padronização do KNN
StandardScaler()
O peso pode ter valores na casa das centenas, enquanto o código da cor é
pequeno. O StandardScaler transforma as características para uma
escala comparável, evitando que o peso domine a distância apenas por ter
números maiores.

Usamos make_pipeline para aplicar a padronização e depois o KNN. O
pipeline ajusta o scaler somente com os dados de treinamento.
fit()
arvore.fit(dados_treino, frutas_treino)
O método fit() é o treinamento. Ele recebe exemplos e os rótulos
corretos.
predict()
previsoes_arvore = arvore.predict(dados_teste)
O método predict() pede ao modelo que estime a classe de exemplos
novos.
Acurácia
accuracy_score calcula a proporção de previsões corretas:

Acurácia = quantidade de previsões corretas ÷ quantidade total de
previsões
Matriz de confusão
A matriz compara classes reais (linhas) com classes previstas (colunas),
na ordem indicada em categorias.

Por exemplo:
[[2 0 0]
 [0 2 0]
 [0 0 2]]
Com a ordem Maçã, Laranja, Banana, isso mostra dois exemplos corretos de
cada classe e nenhuma confusão no conjunto de teste.
Precision, recall e F1-score
classification_report apresenta:
- Precision: entre os exemplos previstos como uma classe, quantos
  eram dessa classe.
- Recall: entre os exemplos que realmente pertenciam à classe,
  quantos foram encontrados.
- F1-score: medida que combina precision e recall.
- Support: quantidade de exemplos reais de cada classe no teste.
Salvar o modelo
joblib.dump(arvore, "modelo_frutas.joblib")
Salva o modelo treinado em um arquivo para poder carregá-lo depois.

O modelo é ajustado com todos os dados somente depois da avaliação. Isso
permite usar os exemplos disponíveis para o modelo final, sem contaminar
a avaliação feita no conjunto de teste.
9. Executar o treinamento e a avaliação
Com o ambiente virtual ativado e dentro da pasta do projeto:
python comparar_modelos.py
Você deverá ver os resultados da comparação, as matrizes, os relatórios,
a confirmação de que o modelo foi salvo e as regras aprendidas.

Nos dados atuais, os resultados de teste observados foram 100% para
ambos os modelos. Isso é esperado para este pequeno conjunto artificial,
mas não garante 100% de acerto em frutas reais.
10. Criar o programa para usar o modelo salvo
Crie o arquivo usar_modelo.py.
import joblib
from sklearn.tree import export_text

# 1. Carregar o modelo salvo
ia = joblib.load("modelo_frutas.joblib")

# 2. Pedir o peso, verificando se é válido
while True:
    try:
        peso = float(input("Digite o peso da fruta em gramas: "))

        if peso <= 0:
            print("O peso deve ser maior que zero.")
            continue

        break

    except ValueError:
        print("Digite um peso válido. Exemplo: 150 ou 150.5")

# 3. Pedir e validar o código da cor
while True:
    print("\\nCódigos de cor:")
    print("0 = Vermelho")
    print("1 = Laranja")
    print("2 = Amarelo")

    try:
        cor = int(input("Digite o código da cor: "))

        if cor not in [0, 1, 2]:
            print("Código inválido. Digite 0, 1 ou 2.")
            continue

        break

    except ValueError:
        print("Digite apenas um número inteiro: 0, 1 ou 2.")

# 4. Organizar os dados no formato esperado
fruta_nova = [[peso, cor]]

# 5. Fazer a previsão
previsao = ia.predict(fruta_nova)

# 6. Mostrar a classe prevista
print("\\nFruta identificada:", previsao[0])

# 7. Mostrar as regras da árvore com nomes claros
regras = export_text(
    ia,
    feature_names=["Peso (g)", "Código da cor"]
)

print("\\nRegras aprendidas pela IA:")
print(regras)
Conceitos novos
- joblib.load(...) carrega o modelo salvo.
- input(...) recebe o que a pessoa digita.
- float(...) converte o peso para número decimal.
- int(...) converte o código da cor para número inteiro.
- while True repete a pergunta até obter uma entrada válida.
- try/except ValueError captura entradas que não podem ser
  convertidas.
- continue volta ao início do laço.
- break encerra o laço quando o valor é válido.
- ia.predict(...) faz a classificação.
11. Executar a IA interativa
Execute:
python usar_modelo.py
Exemplo de entrada:
Digite o peso da fruta em gramas: 150

Códigos de cor:
0 = Vermelho
1 = Laranja
2 = Amarelo
Digite o código da cor: 1
Resultado esperado com o modelo atual:
Fruta identificada: Laranja
A árvore atual aprendeu regras semelhantes a:
|--- Peso (g) <= 135.00
|   |--- class: Banana
|--- Peso (g) >  135.00
|   |--- Código da cor <= 0.50
|   |   |--- class: Maçã
|   |--- Código da cor >  0.50
|   |   |--- class: Laranja
Assim, 150 g passa pela condição de peso maior que 135. O código de cor
1 é maior que 0.5, então a árvore prevê Laranja.
12. Fluxo completo do projeto
Dados de frutas + rótulos
          |
          v
Separar treinamento e teste
          |
          v
Treinar Árvore de Decisão e KNN
          |
          v
Avaliar modelos com dados de teste
          |
          v
Treinar árvore com todos os dados
          |
          v
Salvar modelo_frutas.joblib
          |
          v
usar_modelo.py carrega o arquivo
          |
          v
Usuário digita peso e código da cor
          |
          v
Modelo prevê a classe da fruta
13. Estrutura dos arquivos
A pasta do projeto deverá ficar aproximadamente assim:
Projetos_de_IA/
├── .venv/
├── comparar_modelos.py
├── usar_modelo.py
└── modelo_frutas.joblib
- .venv/: ambiente virtual e bibliotecas do projeto.
- comparar_modelos.py: prepara os dados, treina, avalia e salva a
  árvore.
- usar_modelo.py: carrega o modelo e recebe dados digitados.
- modelo_frutas.joblib: arquivo com o modelo treinado.
O arquivo modelo_frutas.joblib é criado quando você executa
comparar_modelos.py.
14. Problemas comuns
ModuleNotFoundError
Se aparecer que uma biblioteca não foi encontrada, confira se o ambiente
virtual está ativo. Depois instale:
python -m pip install scikit-learn joblib
Arquivo do modelo não encontrado
Se aparecer erro dizendo que modelo_frutas.joblib não existe:
1. Entre na pasta do projeto.
2. Ative o ambiente virtual.
3. Execute primeiro:
python comparar_modelos.py
Esse programa cria o arquivo do modelo.
O resultado não é o que eu esperava
Confira:
- Os dados de treinamento.
- Os rótulos associados a cada exemplo.
- O código de cor digitado.
- As regras que a árvore aprendeu.
O modelo aprende a partir dos exemplos fornecidos; ele não possui
conhecimento natural sobre frutas.
15. Cuidados e próximos passos
Este projeto é um exercício de aprendizado. Os dados são poucos e foram
construídos manualmente. Por isso:
- Não interprete a acurácia de 100% como garantia de desempenho no
  mundo real.
- Acrescente exemplos variados e representativos.
- Use um conjunto de teste independente maior quando tiver mais dados.
- Não use o modelo para decisões importantes.
- Carregue arquivos joblib somente se forem confiáveis: formatos
  baseados em pickle podem executar código durante o carregamento.
Próximas melhorias que podemos estudar:
1. Criar um conjunto de dados maior e mais realista.
2. Adicionar validação cruzada.
3. Comparar diferentes valores de n_neighbors no KNN.
4. Visualizar a árvore de decisão.
5. Criar uma interface gráfica ou uma aplicação web.
6. Aprender a classificar imagens de frutas usando visão computacional.
16. Revisão dos conceitos
Antes de avançar, tente explicar com suas próprias palavras:
1. O que é uma característica (feature)?
2. O que é um rótulo (label)?
3. Por que dividimos os dados em treinamento e teste?
4. O que o método fit() faz?
5. Para que serve predict()?
6. O que significa uma acurácia de 100% em apenas seis exemplos de
   teste?
7. Por que salvamos o modelo em um arquivo?
8. Qual é a diferença entre Árvore de Decisão e KNN?
Se conseguir responder a essas perguntas e reconstruir os arquivos sem
apenas copiar, você estará fixando os fundamentos do fluxo de
aprendizado de máquina que praticamos.

Parabéns pelo progresso! Você já percorreu o ciclo essencial de um
projeto de machine learning: preparar dados, treinar, avaliar, salvar e
usar um modelo.