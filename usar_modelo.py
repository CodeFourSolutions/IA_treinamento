
import joblib
from sklearn.tree import export_text

# 1. Carregar o modelo treinado
ia = joblib.load("modelo_frutas.joblib")

# 2. Validar o peso digitado
while True:
    try:
        peso = float(input("Digite o peso da fruta em gramas: "))

        if peso <= 0:
            print("O peso deve ser maior que zero.")
            continue

        break

    except ValueError:
        print("Digite um peso válido. Exemplo: 150 ou 150.5")

# 3. Validar o código da cor
while True:
    print("\nCódigos de cor:")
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

# 4. Organizar os dados para a IA
fruta_nova = [[peso, cor]]

# 5. Fazer a previsão
previsao = ia.predict(fruta_nova)

# 6. Mostrar o resultado
print("\nFruta identificada:", previsao[0])

# 7. Mostrar as regras aprendidas
regras = export_text(
    ia,
    feature_names=["Peso (g)", "Código da cor"]
)

print("\nRegras aprendidas pela IA:")
print(regras)
