from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

# ==========================================
# CONFIGURAÇÃO DA API
# ==========================================

app = FastAPI(
    title="Meteo Solution — Disaster Prediction API",
    description="API de previsão de desastres naturais baseada em dados climáticos e geográficos.",
    version="1.0.0"
)

# Carrega o modelo treinado
MODEL_PATH = "model/disaster_model.pkl"
modelo = joblib.load(MODEL_PATH)

# Mapeamentos
NIVEL_URBANIZACAO = {"baixo": 0, "medio": 1, "alto": 2, "muito_alto": 3}
TIPO_SOLO = {"arenoso": 0, "argiloso": 1, "rochoso": 2}

NIVEL_RISCO = {
    "Nenhum": "Baixo",
    "Seca": "Moderado",
    "Enchente": "Alto",
    "Deslizamento": "Alto",
    "Tempestade": "Muito Alto"
}

# ==========================================
# SCHEMAS
# ==========================================

class PrevisaoRequest(BaseModel):
    precipitacao_mm: float = Field(..., ge=0, description="Precipitação em mm")
    temperatura_c: float = Field(..., description="Temperatura em Celsius")
    umidade_percentual: float = Field(..., ge=0, le=100, description="Umidade relativa do ar em %")
    velocidade_vento_kmh: float = Field(..., ge=0, description="Velocidade do vento em km/h")
    pressao_hpa: float = Field(..., description="Pressão atmosférica em hPa")
    declividade_percentual: float = Field(..., ge=0, description="Declividade do terreno em %")
    distancia_rio_metros: float = Field(..., ge=0, description="Distância do rio mais próximo em metros")
    nivel_urbanizacao: str = Field(..., description="Nível de urbanização: baixo, medio, alto, muito_alto")
    tipo_solo: str = Field(..., description="Tipo de solo: arenoso, argiloso, rochoso")

class PrevisaoResponse(BaseModel):
    tipo_desastre: str
    probabilidade: float
    nivel_risco: str
    probabilidades_por_classe: dict
    aviso: str

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
def root():
    return {
        "api": "Meteo Solution — Disaster Prediction API",
        "version": "1.0.0",
        "status": "online",
        "docs": "/docs"
    }

@app.get("/health")
def health():
    return {"status": "healthy", "modelo_carregado": os.path.exists(MODEL_PATH)}

@app.post("/predict", response_model=PrevisaoResponse)
def predict(request: PrevisaoRequest):

    # Valida entradas categóricas
    if request.nivel_urbanizacao not in NIVEL_URBANIZACAO:
        return {"erro": f"nivel_urbanizacao inválido. Use: {list(NIVEL_URBANIZACAO.keys())}"}

    if request.tipo_solo not in TIPO_SOLO:
        return {"erro": f"tipo_solo inválido. Use: {list(TIPO_SOLO.keys())}"}

    # Prepara features para o modelo
    features = np.array([[
        request.precipitacao_mm,
        request.temperatura_c,
        request.umidade_percentual,
        request.velocidade_vento_kmh,
        request.pressao_hpa,
        request.declividade_percentual,
        request.distancia_rio_metros,
        NIVEL_URBANIZACAO[request.nivel_urbanizacao],
        TIPO_SOLO[request.tipo_solo]
    ]])

    # Previsão
    tipo_previsto = modelo.predict(features)[0]
    probabilidades = modelo.predict_proba(features)[0]
    classes = modelo.classes_

    # Probabilidade da classe prevista
    idx = list(classes).index(tipo_previsto)
    probabilidade = round(float(probabilidades[idx]), 4)

    # Probabilidades por classe
    prob_por_classe = {
        classe: round(float(prob), 4)
        for classe, prob in zip(classes, probabilidades)
    }

    # Nível de risco
    nivel = NIVEL_RISCO.get(tipo_previsto, "Indefinido")

    # Aviso contextualizado
    avisos = {
        "Enchente": "Risco de enchente detectado. Evite áreas próximas a rios e regiões baixas.",
        "Deslizamento": "Risco de deslizamento detectado. Afaste-se de encostas e áreas com alta declividade.",
        "Tempestade": "Risco de tempestade severa. Procure abrigo, evite áreas abertas e árvores isoladas.",
        "Seca": "Condições de seca identificadas. Risco de incêndios e escassez hídrica na região.",
        "Nenhum": "Condições climáticas estáveis. Nenhum risco imediato identificado."
    }

    return PrevisaoResponse(
        tipo_desastre=tipo_previsto,
        probabilidade=probabilidade,
        nivel_risco=nivel,
        probabilidades_por_classe=prob_por_classe,
        aviso=avisos[tipo_previsto]
    )