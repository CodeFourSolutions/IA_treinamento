# 🍎 Fruit Classifier | Inteligência Artificial

**Sistema de classificação de frutas utilizando Machine Learning e Python.**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-green)](https://scikit-learn.org/)
[![Scikit-learn](https://img.shields.io/badge/Library-scikit--learn-orange)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Em%20desenvolvimento-yellow)]()

---

## 📌 Visão geral

O **Fruit Classifier** é um projeto educacional de Inteligência Artificial desenvolvido em Python, com o objetivo de explorar os fundamentos do aprendizado de máquina por meio da classificação de frutas.

A aplicação utiliza um algoritmo de **Árvore de Decisão (*Decision Tree*)**, capaz de identificar padrões em dados de treinamento e realizar previsões com base nas características fornecidas.

Nesta etapa, o modelo utiliza atributos numéricos, como peso e código de cor, para classificar frutas em categorias predefinidas.

O projeto está em desenvolvimento incremental, priorizando a compreensão dos conceitos fundamentais de Machine Learning e a aplicação de boas práticas de desenvolvimento de software.

## 🎯 Objetivos

- Implementar um modelo de classificação utilizando Machine Learning.
- Compreender os fundamentos do aprendizado supervisionado.
- Preparar e organizar dados para treinamento.
- Treinar um modelo utilizando a biblioteca scikit-learn.
- Realizar previsões a partir de novos dados.
- Avaliar o desempenho do modelo.
- Aplicar boas práticas de organização, documentação e versionamento.

## ⚙️ Tecnologias

| Tecnologia | Aplicação |
|---|---|
| Python | Desenvolvimento da aplicação |
| scikit-learn | Implementação do modelo de Machine Learning |
| Decision Tree | Algoritmo de classificação |
| Visual Studio Code | Ambiente de desenvolvimento |
| Git | Controle de versão |

## 🧠 Funcionamento

O modelo recebe informações numéricas que representam características de uma fruta.

| Atributo | Descrição |
|---|---|
| Peso | Peso da fruta em gramas |
| Código de cor | Representação numérica da cor |

Durante o treinamento, o algoritmo analisa exemplos previamente classificados e identifica padrões associados a cada categoria.

Após o treinamento, o modelo pode receber novos dados e produzir uma previsão de classificação.

### Categorias de classificação

- 🍎 Maçã
- 🍊 Laranja
- 🍌 Banana

### Algoritmo utilizado

O projeto utiliza o algoritmo **Decision Tree Classifier**, disponibilizado pela biblioteca scikit-learn.

Uma árvore de decisão realiza classificações por meio de condições organizadas em uma estrutura semelhante a uma árvore.

Exemplo conceitual:

```text
                 Peso > 190 g?
                 /          \
               Sim          Não
               |             |
            Laranja      Verificar cor
```

O exemplo acima é apenas ilustrativo e não representa necessariamente as regras aprendidas pelo modelo atual.

## 📁 Estrutura do projeto

```text
Projetos_de_IA/
├── .venv/
├── minha_ia.py
├── README.md
└── README_EN.md
```

| Arquivo / Diretório | Descrição |
|---|---|
| `.venv/` | Ambiente virtual Python |
| `minha_ia.py` | Código principal da aplicação |
| `README.md` | Documentação em português |
| `README_EN.md` | Documentação em inglês |

> O diretório `.venv/` é utilizado para isolar as dependências do projeto e não deve ser versionado.

## 🚀 Instalação e execução

### Pré-requisitos

Antes de iniciar, certifique-se de possuir:

- Python 3 instalado
- pip disponível
- Git instalado (opcional)

### 1. Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
```

Acesse o diretório do projeto:

```bash
cd Projetos_de_IA
```

### 2. Criar o ambiente virtual

```bash
python3 -m venv .venv
```

### 3. Ativar o ambiente virtual

No Linux:

```bash
source .venv/bin/activate
```

### 4. Instalar as dependências

```bash
python -m pip install scikit-learn
```

### 5. Executar a aplicação

```bash
python minha_ia.py
```

Após a execução, o programa apresentará as previsões geradas pelo modelo, conforme a implementação atual.

## 📚 Conceitos aplicados

### Aprendizado supervisionado

O aprendizado supervisionado utiliza dados previamente classificados para ensinar um modelo a reconhecer padrões e realizar previsões.

### Classificação

A classificação é uma tarefa de Machine Learning na qual o modelo atribui uma categoria a uma determinada entrada com base nos padrões aprendidos.

### Árvore de decisão

Uma árvore de decisão organiza regras de classificação em uma estrutura hierárquica de decisões.

### Treinamento e avaliação

A separação entre dados de treinamento e teste permite avaliar o comportamento do modelo em exemplos que não foram utilizados durante o treinamento.

Essa abordagem ajuda a verificar a capacidade de generalização do modelo.

## 📈 Roadmap

- [x] Configuração inicial do ambiente Python
- [x] Implementação inicial de um modelo de classificação
- [x] Utilização do algoritmo Decision Tree
- [ ] Separação entre dados de treinamento e teste
- [ ] Implementação de métricas de avaliação
- [ ] Análise da precisão do modelo
- [ ] Organização das dependências do projeto
- [ ] Expansão e melhoria do conjunto de dados
- [ ] Aprimoramento da estrutura do código

## 📌 Status

**Em desenvolvimento**

O projeto encontra-se em sua fase inicial, com foco na implementação e compreensão dos fundamentos de Machine Learning.

As funcionalidades serão aprimoradas gradualmente conforme a evolução do projeto.

## ⚠️ Limitações

Os dados utilizados nesta etapa possuem finalidade exclusivamente educacional.

O modelo ainda não foi desenvolvido ou validado para aplicações reais de identificação de frutas.

Sua finalidade é demonstrar conceitos básicos de treinamento, classificação e previsão utilizando Machine Learning.

## 👨‍💻 Autor

**Code Four Solutions**

Desenvolvido como parte de um projeto de estudos em Inteligência Artificial e Machine Learning.

---

<p align="center">
  <strong>Explorando Inteligência Artificial, uma etapa de cada vez.</strong>
</p>