import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# ==========================================
# 1. GERAÇÃO DO DATASET SINTÉTICO
# ==========================================

np.random.seed(42)
n_samples = 5000

def gerar_dataset():
    dados = []

    for _ in range(n_samples):
        tipo = np.random.choice(
            ['Enchente', 'Deslizamento', 'Tempestade', 'Seca', 'Nenhum'],
            p=[0.25, 0.20, 0.25, 0.15, 0.15]
        )

        if tipo == 'Enchente':
            amostra = {
                'precipitacao_mm': np.random.uniform(80, 200) + np.random.normal(0, 15),
                'temperatura_c': np.random.uniform(18, 32) + np.random.normal(0, 3),
                'umidade_percentual': np.random.uniform(80, 100) + np.random.normal(0, 5),
                'velocidade_vento_kmh': np.random.uniform(10, 80) + np.random.normal(0, 10),
                'pressao_hpa': np.random.uniform(985, 1015) + np.random.normal(0, 5),
                'declividade_percentual': np.random.uniform(0, 25) + np.random.normal(0, 5),
                'distancia_rio_metros': np.random.uniform(0, 800) + np.random.normal(0, 100),
                'nivel_urbanizacao_cod': np.random.choice([1, 2, 3]),
                'tipo_solo_cod': np.random.choice([0, 1, 2]),
            }

        elif tipo == 'Deslizamento':
            amostra = {
                'precipitacao_mm': np.random.uniform(50, 180) + np.random.normal(0, 15),
                'temperatura_c': np.random.uniform(15, 30) + np.random.normal(0, 3),
                'umidade_percentual': np.random.uniform(70, 100) + np.random.normal(0, 5),
                'velocidade_vento_kmh': np.random.uniform(5, 60) + np.random.normal(0, 10),
                'pressao_hpa': np.random.uniform(980, 1015) + np.random.normal(0, 5),
                'declividade_percentual': np.random.uniform(20, 60) + np.random.normal(0, 5),
                'distancia_rio_metros': np.random.uniform(0, 1500) + np.random.normal(0, 200),
                'nivel_urbanizacao_cod': np.random.choice([0, 1, 2]),
                'tipo_solo_cod': np.random.choice([1, 2]),
            }

        elif tipo == 'Tempestade':
            amostra = {
                'precipitacao_mm': np.random.uniform(30, 150) + np.random.normal(0, 15),
                'temperatura_c': np.random.uniform(10, 28) + np.random.normal(0, 3),
                'umidade_percentual': np.random.uniform(65, 95) + np.random.normal(0, 5),
                'velocidade_vento_kmh': np.random.uniform(50, 150) + np.random.normal(0, 15),
                'pressao_hpa': np.random.uniform(955, 1000) + np.random.normal(0, 8),
                'declividade_percentual': np.random.uniform(0, 35) + np.random.normal(0, 5),
                'distancia_rio_metros': np.random.uniform(0, 4000) + np.random.normal(0, 300),
                'nivel_urbanizacao_cod': np.random.choice([0, 1, 2, 3]),
                'tipo_solo_cod': np.random.choice([0, 1, 2]),
            }

        elif tipo == 'Seca':
            amostra = {
                'precipitacao_mm': np.random.uniform(0, 25) + np.random.normal(0, 5),
                'temperatura_c': np.random.uniform(26, 45) + np.random.normal(0, 3),
                'umidade_percentual': np.random.uniform(10, 45) + np.random.normal(0, 5),
                'velocidade_vento_kmh': np.random.uniform(5, 35) + np.random.normal(0, 8),
                'pressao_hpa': np.random.uniform(1008, 1025) + np.random.normal(0, 5),
                'declividade_percentual': np.random.uniform(0, 25) + np.random.normal(0, 5),
                'distancia_rio_metros': np.random.uniform(300, 5000) + np.random.normal(0, 300),
                'nivel_urbanizacao_cod': np.random.choice([0, 1, 2, 3]),
                'tipo_solo_cod': np.random.choice([0, 1, 2]),
            }

        else:
            amostra = {
                'precipitacao_mm': np.random.uniform(0, 45) + np.random.normal(0, 8),
                'temperatura_c': np.random.uniform(16, 30) + np.random.normal(0, 3),
                'umidade_percentual': np.random.uniform(35, 72) + np.random.normal(0, 5),
                'velocidade_vento_kmh': np.random.uniform(0, 35) + np.random.normal(0, 8),
                'pressao_hpa': np.random.uniform(1008, 1022) + np.random.normal(0, 4),
                'declividade_percentual': np.random.uniform(0, 15) + np.random.normal(0, 3),
                'distancia_rio_metros': np.random.uniform(400, 5000) + np.random.normal(0, 300),
                'nivel_urbanizacao_cod': np.random.choice([0, 1, 2, 3]),
                'tipo_solo_cod': np.random.choice([0, 1, 2]),
            }

        # Clipa valores para faixas realistas
        amostra['precipitacao_mm'] = max(0, amostra['precipitacao_mm'])
        amostra['umidade_percentual'] = min(100, max(0, amostra['umidade_percentual']))
        amostra['declividade_percentual'] = max(0, amostra['declividade_percentual'])
        amostra['distancia_rio_metros'] = max(0, amostra['distancia_rio_metros'])
        amostra['tipo_desastre'] = tipo
        dados.append(amostra)

    return pd.DataFrame(dados)

# ==========================================
# 2. TREINAMENTO DO MODELO
# ==========================================

print("Gerando dataset...")
df = pd.read_csv('data/dataset_combinado.csv')
print(f"Dataset carregado: {len(df)} amostras")
print(f"Distribuição:\n{df['tipo_desastre'].value_counts()}\n")

X = df.drop('tipo_desastre', axis=1)
y = df['tipo_desastre']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Treinando modelo Random Forest...")
modelo = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
modelo.fit(X_train, y_train)

# ==========================================
# 3. AVALIAÇÃO DO MODELO
# ==========================================

y_pred = modelo.predict(X_test)
acuracia = accuracy_score(y_test, y_pred)

print(f"\nAcurácia: {acuracia:.2%}")
print("\nRelatório completo:")
print(classification_report(y_test, y_pred))

# ==========================================
# 4. SALVANDO O MODELO
# ==========================================

os.makedirs('model', exist_ok=True)
joblib.dump(modelo, 'model/disaster_model.pkl')
print("Modelo salvo em model/disaster_model.pkl")