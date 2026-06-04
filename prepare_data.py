import pandas as pd
import numpy as np

np.random.seed(42)

def gerar_classe(n, precip, temp, umid, vento, pressao, decliv, dist_rio, urb_opts, solo_opts, tipo):
    return pd.DataFrame({
        'precipitacao_mm':        np.clip(np.random.normal(precip[0], precip[1], n), 0, 300),
        'temperatura_c':          np.clip(np.random.normal(temp[0], temp[1], n), -5, 50),
        'umidade_percentual':     np.clip(np.random.normal(umid[0], umid[1], n), 0, 100),
        'velocidade_vento_kmh':   np.clip(np.random.normal(vento[0], vento[1], n), 0, 200),
        'pressao_hpa':            np.clip(np.random.normal(pressao[0], pressao[1], n), 940, 1040),
        'declividade_percentual': np.clip(np.random.normal(decliv[0], decliv[1], n), 0, 90),
        'distancia_rio_metros':   np.clip(np.random.normal(dist_rio[0], dist_rio[1], n), 0, 10000),
        'nivel_urbanizacao_cod':  np.random.choice(urb_opts, n),
        'tipo_solo_cod':          np.random.choice(solo_opts, n),
        'tipo_desastre':          tipo
    })

n = 1500

# Parâmetros: (media, desvio_padrao_grande_para_sobreposicao)
enchente     = gerar_classe(n, (120,40), (25,6), (88,10), (30,15), (1000,10), (8,8),   (250,200),  [1,2,3], [0,1,2], 'Enchente')
deslizamento = gerar_classe(n, (95,40),  (22,6), (82,12), (32,16), (998,12),  (38,14), (500,400),  [0,1,2], [1,2],   'Deslizamento')
tempestade   = gerar_classe(n, (70,35),  (19,6), (78,12), (95,25), (975,15),  (15,12), (1500,1000),[0,1,2,3],[0,1,2],'Tempestade')
seca         = gerar_classe(n, (8,6),    (36,5), (18,8),  (18,8),  (1018,5),  (8,6),   (3500,1500),[0,1,2,3],[0,1],  'Seca')
nenhum       = gerar_classe(n, (25,12),  (23,4), (55,10), (18,8),  (1015,4),  (8,5),   (1500,800), [0,1,2,3],[0,1,2],'Nenhum')

print("Processando dataset de Enchente real...")
flood_raw = pd.read_csv('data/dataset-flood/train.csv')
n_flood = len(flood_raw)

flood_real = pd.DataFrame({
    'precipitacao_mm':        np.clip(flood_raw['MonsoonIntensity'] * 15 + np.random.normal(0, 20, n_flood), 0, 300),
    'temperatura_c':          np.clip(np.random.normal(26, 6, n_flood), 15, 40),
    'umidade_percentual':     np.clip((flood_raw['Urbanization'] * 8 + 40) + np.random.normal(0, 10, n_flood), 0, 100),
    'velocidade_vento_kmh':   np.clip(np.random.normal(30, 15, n_flood), 0, 80),
    'pressao_hpa':            np.clip(1013 - flood_raw['MonsoonIntensity'] * 2 + np.random.normal(0, 8, n_flood), 975, 1025),
    'declividade_percentual': np.clip(np.random.normal(8, 8, n_flood), 0, 40),
    'distancia_rio_metros':   np.clip(np.random.normal(300, 300, n_flood), 0, 1500),
    'nivel_urbanizacao_cod':  (flood_raw['Urbanization'] / 2.5).astype(int).clip(0, 3),
    'tipo_solo_cod':          np.random.choice([0, 1, 2], n_flood),
})

flood_enchente_real = flood_real[flood_raw['FloodProbability'].values >= 0.6].copy()
flood_enchente_real['tipo_desastre'] = 'Enchente'
flood_enchente_real = flood_enchente_real.sample(min(1500, len(flood_enchente_real)), random_state=42)
print(f"  Enchente real: {len(flood_enchente_real)} amostras")

# Combina enchente sintética com real
enchente_final = pd.concat([
    enchente.sample(500, random_state=42),
    flood_enchente_real
], ignore_index=True)

print("\nCombinando datasets...")
df_final = pd.concat([
    enchente_final,
    deslizamento,
    tempestade,
    seca,
    nenhum
], ignore_index=True)

df_final['precipitacao_mm']        = df_final['precipitacao_mm'].clip(0, 300)
df_final['umidade_percentual']     = df_final['umidade_percentual'].clip(0, 100)
df_final['declividade_percentual'] = df_final['declividade_percentual'].clip(0, 90)
df_final['distancia_rio_metros']   = df_final['distancia_rio_metros'].clip(0, 10000)
df_final['velocidade_vento_kmh']   = df_final['velocidade_vento_kmh'].clip(0, 200)

df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)
df_final.to_csv('data/dataset_combinado.csv', index=False)

print(f"\n✓ Dataset final: {len(df_final)} amostras")
print(f"Distribuição:\n{df_final['tipo_desastre'].value_counts()}")