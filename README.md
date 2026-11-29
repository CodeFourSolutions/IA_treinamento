
# Projeto de Inteligência Artificial — Classificador de Frutas

## Sobre o projeto

Este projeto tem como objetivo desenvolver uma aplicação simples de Inteligência Artificial utilizando Python e técnicas de aprendizado de máquina (*Machine Learning*).

A aplicação utiliza um modelo de árvore de decisão para classificar frutas com base em características fornecidas, como peso e código da cor.

O projeto está sendo desenvolvido de forma gradual, com foco no aprendizado dos fundamentos da programação em Python, preparação de dados, treinamento de modelos e avaliação de resultados.

## Objetivos

- Aprender os fundamentos de Inteligência Artificial.
- Compreender o funcionamento do aprendizado de máquina.
- Preparar dados para treinamento de modelos.
- Treinar um modelo de classificação.
- Realizar previsões com novos dados.
- Avaliar o desempenho do modelo.
- Desenvolver boas práticas de organização e documentação de código.

## Tecnologias utilizadas

- **Python** — linguagem de programação.
- **scikit-learn** — biblioteca de aprendizado de máquina.
- **Decision Tree Classifier** — algoritmo de classificação baseado em árvore de decisão.
- **Visual Studio Code** — ambiente de desenvolvimento.
- **Git** — controle de versão.

## Como funciona

O modelo recebe características numéricas de uma fruta:

| Característica | Descrição |
|---|---|
| Peso | Peso da fruta em gramas |
| Código da cor | Valor numérico que representa a cor |

Com base nos exemplos utilizados durante o treinamento, o modelo aprende padrões e utiliza esses padrões para prever a categoria de uma nova fruta.

As categorias utilizadas nesta etapa são:

- Maçã
- Laranja
- Banana

## Estrutura do projeto

```text
Projetos_de_IA/
├── .venv/
├── minha_ia.py
└── README.md
```

- `.venv/` — ambiente virtual Python.
- `minha_ia.py` — código principal da aplicação.
- `README.md` — documentação do projeto.

> A pasta `.venv` contém o ambiente virtual Python e não deve ser incluída no controle de versão.

## Requisitos

Para executar o projeto, é necessário ter instalado:

- Python 3
- pip
- Git (opcional, para controle de versão)

## Instalação

### 1. Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
```

Entre na pasta do projeto:

```bash
cd Projetos_de_IA
```

> Substitua `URL_DO_REPOSITORIO` pelo endereço real do repositório Git.

### 2. Criar o ambiente virtual

```bash
python3 -m venv .venv
```

### 3. Ativar o ambiente virtual

No Linux:

```bash
source .venv/bin/activate
```

### 4. Instalar a biblioteca necessária

```bash
python -m pip install scikit-learn
```

## Como executar

Com o ambiente virtual ativado, execute:

```bash
python minha_ia.py
```

O programa apresentará as previsões realizadas pelo modelo e, conforme a etapa de desenvolvimento, informações sobre seu desempenho.

## Conceitos de Machine Learning utilizados

### Aprendizado supervisionado

O modelo recebe exemplos que possuem características e categorias conhecidas. Durante o treinamento, ele utiliza esses exemplos para aprender a classificar novos dados.

### Árvore de decisão

Uma árvore de decisão é um modelo que realiza decisões por meio de condições.

Exemplo simplificado:

```text
Peso > 190 gramas?
├── Sim: Laranja
└── Não: Verificar a cor
```

### Treinamento e teste

Os dados podem ser divididos em dois grupos:

- **Treinamento:** utilizados para ensinar o modelo.
- **Teste:** utilizados para avaliar o modelo com exemplos que não participaram do treinamento.

Essa separação ajuda a verificar se o modelo consegue generalizar para dados novos.

## Status do projeto

**Em desenvolvimento.**

O projeto está na fase inicial de aprendizado e implementação dos fundamentos de Machine Learning.

As próximas etapas incluem:

- Separação dos dados de treinamento e teste.
- Avaliação da precisão do modelo.
- Análise das previsões.
- Melhorias na organização do código.
- Expansão do conjunto de dados.
- Evolução do modelo de classificação.

## Observação

Os dados utilizados atualmente são exemplos didáticos e simplificados.

O modelo ainda não representa um sistema confiável de identificação de frutas no mundo real. Seu objetivo principal é demonstrar os conceitos básicos de treinamento e classificação de modelos de aprendizado de máquina.

## Autor

**Code Four Solutions**

Projeto educacional de Inteligência Artificial desenvolvido com Python.



# Artificial Intelligence Project — Fruit Classifier

## About the Project

This project aims to develop a simple Artificial Intelligence application using Python and Machine Learning techniques.

The application uses a Decision Tree model to classify fruits based on specific features, such as weight and color code.

The project is being developed step by step, focusing on learning the fundamentals of Python programming, data preparation, model training, and performance evaluation.

## Project Goals

- Learn the fundamentals of Artificial Intelligence.
- Understand how Machine Learning works.
- Prepare datasets for model training.
- Train a classification model.
- Make predictions using new data.
- Evaluate model performance.
- Apply good code organization and documentation practices.

## Technologies Used

- **Python** — programming language.
- **scikit-learn** — Machine Learning library.
- **Decision Tree Classifier** — classification algorithm based on decision trees.
- **Visual Studio Code** — development environment.
- **Git** — version control system.

## How It Works

The model receives numerical features describing a fruit:

| Feature | Description |
|---|---|
| Weight | Fruit weight in grams |
| Color code | Numerical value representing the fruit's color |

Based on the examples provided during training, the model learns patterns and uses them to predict the category of a new fruit.

The categories used in this stage are:

- Apple
- Orange
- Banana

## Project Structure

```text
Projetos_de_IA/
├── .venv/
├── minha_ia.py
├── README.md
└── README_EN.md
```

- `.venv/` — Python virtual environment.
- `minha_ia.py` — main application source code.
- `README.md` — Portuguese project documentation.
- `README_EN.md` — English project documentation.

> The `.venv` directory contains the Python virtual environment and should not be included in version control.

## Requirements

To run this project, you need:

- Python 3
- pip
- Git (optional, for version control)

## Installation

### 1. Clone the repository

```bash
git clone REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Projetos_de_IA
```

> Replace `REPOSITORY_URL` with the actual Git repository URL.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the virtual environment

On Linux:

```bash
source .venv/bin/activate
```

### 4. Install the required library

```bash
python -m pip install scikit-learn
```

## How to Run

With the virtual environment activated, run:

```bash
python minha_ia.py
```

The program will display the predictions made by the model and, depending on the development stage, information about its performance.

## Machine Learning Concepts

### Supervised Learning

The model receives examples with known features and categories. During training, it uses these examples to learn how to classify new data.

### Decision Tree

A decision tree is a model that makes decisions based on conditions.

Simplified example:

```text
Weight > 190 grams?
├── Yes: Orange
└── No: Check the color
```

### Training and Testing

The dataset can be divided into two groups:

- **Training set:** used to teach the model.
- **Test set:** used to evaluate the model with examples that were not used during training.

This separation helps determine whether the model can generalize to new data.

## Project Status

**In development.**

The project is currently in its initial learning and implementation stage, covering the fundamentals of Machine Learning.

Planned next steps include:

- Splitting the dataset into training and testing sets.
- Evaluating model accuracy.
- Analyzing predictions.
- Improving code organization.
- Expanding the dataset.
- Enhancing the classification model.

## Disclaimer

The data currently used are simplified educational examples.

The model is not yet a reliable real-world fruit identification system. Its main purpose is to demonstrate the basic concepts of training and classification in Machine Learning.

## Author

**Code Four Solutions**

Educational Artificial Intelligence project developed with Python.

