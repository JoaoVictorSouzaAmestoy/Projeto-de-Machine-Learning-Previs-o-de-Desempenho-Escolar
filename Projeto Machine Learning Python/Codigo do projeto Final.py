# =============================================================================
# SISTEMA DE PREVISÃO ESCOLAR COM CHATBOT INTEGRADO 
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score
from sklearn.neural_network import MLPRegressor
import random
import re
import os

plt.style.use('default')
sns.set_palette("husl")

print("=== INICIALIZANDO SISTEMA DE PREVISÃO ESCOLAR ===\n")

# --------------------------
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# --------------------------

def carregar_datasets():
    try:
        df_mat = pd.read_csv('student-mat.csv', sep=';')
        df_por = pd.read_csv('student-por.csv', sep=';')
    except FileNotFoundError as e:
        print(f" Erro ao carregar arquivos: {e}")
        print("Verifique se os arquivos estão no diretório correto")
        raise
    df_mat['course'] = 'math'
    df_por['course'] = 'portuguese'
    df_comb = pd.concat([df_mat, df_por], ignore_index=True)
    print(f"Dataset combinado: {df_comb.shape[0]} linhas x {df_comb.shape[1]} colunas")
    return df_comb


def eda(df):
    print("\n=== ANÁLISE EXPLORATÓRIA DOS DADOS ===\n")
    print(" Informações da base:")
    print(df.info())
    print("\nEstatísticas descritivas:")
    print(df.describe())
    missing = df.isnull().sum()
    print("\nValores missing por coluna:")
    print(missing[missing > 0] if missing.any() else " Nenhum valor missing encontrado")
    plt.figure(figsize=(10, 6))
    sns.histplot(df['G3'], bins=20, kde=True)
    plt.title('Distribuição da Nota Final (G3)')
    plt.xlabel('Nota Final (G3)')
    plt.ylabel('Frequência')
    plt.grid(True, alpha=0.3)
    plt.show()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Matriz de Correlação entre Variáveis Numéricas')
    plt.tight_layout()
    plt.show()
    print("\n Correlações com G3 (ordenadas):")
    for col, c in corr['G3'].sort_values(ascending=False).items():
        if col != 'G3':
            print(f"  {col}: {c:.3f}")

# --------------------------
# 2. PREPROCESSAMENTO E ENGENHARIA
# --------------------------

def preprocess(df):
    dfp = df.copy()
    dfp['status'] = dfp['G3'].apply(lambda x: 'Aprovado' if x >= 10 else 'Reprovado')
    dfp['avg_G1_G2'] = (dfp['G1'] + dfp['G2']) / 2
    dfp['total_failures'] = dfp['failures']
    dfp['study_absence_ratio'] = dfp['studytime'] / (dfp['absences'] + 1)
    print(" Novas features criadas: avg_G1_G2, total_failures, study_absence_ratio")

    numeric_features = dfp.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = dfp.select_dtypes(include=['object']).columns.tolist()
    numeric_features = [c for c in numeric_features if c not in ['G3', 'status']]
    categorical_features = [c for c in categorical_features if c != 'status']

    print(f" Variáveis numéricas: {len(numeric_features)}")
    print(f"Variáveis categóricas: {len(categorical_features)}")

    label_enc = {}
    print("\nCodificando variáveis categóricas:")
    for col in categorical_features:
        le = LabelEncoder()
        dfp[col] = le.fit_transform(dfp[col].astype(str))
        label_enc[col] = le
        print(f"   {col}: {len(le.classes_)} categorias")

    status_encoder = LabelEncoder()
    dfp['status_encoded'] = status_encoder.fit_transform(dfp['status'])
    print(f"Status codificado: {list(status_encoder.classes_)}")

    X = dfp[numeric_features]
    y_reg = dfp['G3']
    y_cls = dfp['status_encoded']
    print(f"\n Shape final: X={X.shape}, y_regression={y_reg.shape}, y_classification={y_cls.shape}")

    return dfp, X, y_reg, y_cls, label_enc, status_encoder

# --------------------------
# 3. DIVISÃO, ESCALONAMENTO E TREINO
# --------------------------

def split_and_scale(X, y_reg, y_cls, test_size=0.3, random_state=42):
    X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=test_size, random_state=random_state)
    y_train_cls = y_cls.loc[X_train.index]
    y_test_cls = y_cls.loc[X_test.index]
    print(f"Divisão dos dados:\n  Treino: {X_train.shape[0]} amostras\n  Teste:  {X_test.shape[0]} amostras\n  Features: {X_train.shape[1]} variáveis")
    print(f"\n Distribuição das classes no teste:")
    print(f"  Aprovados: {sum(y_test_cls == 0)}")
    print(f"  Reprovados: {sum(y_test_cls == 1)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Dados normalizados com StandardScaler")
    return X_train_scaled, X_test_scaled, y_train_reg, y_test_reg, y_train_cls, y_test_cls, scaler

def treinar_modelos(X_train_scaled, y_train_reg):
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train_reg)

    mlp = MLPRegressor(hidden_layer_sizes=(100, 50), activation='relu', solver='adam', max_iter=1000,
                       random_state=42, early_stopping=True, validation_fraction=0.1)
    mlp.fit(X_train_scaled, y_train_reg)

    return lr, mlp

# --------------------------
# 4. AVALIAÇÃO E IMPRESSÃO DE RESULTADOS
# --------------------------
def avaliar(lr, mlp, X_test_scaled, y_test_reg, y_test_cls, X_columns, status_encoder):
    y_pred_lr = lr.predict(X_test_scaled)
    y_pred_mlp = mlp.predict(X_test_scaled)

    rmse_lr = np.sqrt(mean_squared_error(y_test_reg, y_pred_lr))
    mae_lr = mean_absolute_error(y_test_reg, y_pred_lr)
    r2_lr = r2_score(y_test_reg, y_pred_lr)

    rmse_mlp = np.sqrt(mean_squared_error(y_test_reg, y_pred_mlp))
    mae_mlp = mean_absolute_error(y_test_reg, y_pred_mlp)
    r2_mlp = r2_score(y_test_reg, y_pred_mlp)

    # Mapeamento de regressões para classes
    y_pred_class_lr = np.where(y_pred_lr >= 10, 0, 1)
    y_pred_class_mlp = np.where(y_pred_mlp >= 10, 0, 1)

    accuracy_lr = accuracy_score(y_test_cls, y_pred_class_lr)
    accuracy_mlp = accuracy_score(y_test_cls, y_pred_class_mlp)

    print("\n=== VERIFICAÇÃO DOS VALORES ===")
    print("Primeiros 10 valores reais:", y_test_cls.head(10).values)
    print("Primeiras 10 previsões LR:", y_pred_class_lr[:10])
    print("Primeiras 10 previsões MLP:", y_pred_class_mlp[:10])

    total_test = len(y_test_cls)
    print("\n=== RESULTADOS FINAIS ===")
    print("=" * 65)
    print(f"{'Métrica':<20} {'Regressão Linear':<15} {'Rede Neural':<15}")
    print("=" * 65)
    print(f"{'RMSE':<20} {rmse_lr:<15.4f} {rmse_mlp:<15.4f}")
    print(f"{'MAE':<20} {mae_lr:<15.4f} {mae_mlp:<15.4f}")
    print(f"{'R²':<20} {r2_lr:<15.4f} {r2_mlp:<15.4f}")
    print(f"{'ACURÁCIA':<20} {accuracy_lr:<15.4f} {accuracy_mlp:<15.4f}")
    print("=" * 65)

    if accuracy_lr > accuracy_mlp:
        print("  A Regressão Linear obteve melhor acurácia!")
    elif accuracy_mlp > accuracy_lr:
        print("  A Rede Neural obteve melhor acurácia!")
    else:
        print("  Ambos os modelos obtiveram a mesma acurácia!")

    print("\n=== ANÁLISE DETALHADA ===")
    print(f"Distribuição Real no Teste:\n  • Aprovados: {sum(y_test_cls == 0)} alunos ({sum(y_test_cls == 0)/total_test*100:.1f}%)\n  • Reprovados: {sum(y_test_cls == 1)} alunos ({sum(y_test_cls == 1)/total_test*100:.1f}%)")
    print(f"\nPrevisões Regressão Linear:\n  • Aprovados: {sum(y_pred_class_lr == 0)} alunos ({sum(y_pred_class_lr == 0)/total_test*100:.1f}%)\n  • Reprovados: {sum(y_pred_class_lr == 1)} alunos ({sum(y_pred_class_lr == 1)/total_test*100:.1f}%)")
    print(f"\nPrevisões Rede Neural:\n  • Aprovados: {sum(y_pred_class_mlp == 0)} alunos ({sum(y_pred_class_mlp == 0)/total_test*100:.1f}%)\n  • Reprovados: {sum(y_pred_class_mlp == 1)} alunos ({sum(y_pred_class_mlp == 1)/total_test*100:.1f}%)")

    return {
        'rmse_lr': rmse_lr, 'mae_lr': mae_lr, 'r2_lr': r2_lr,
        'rmse_mlp': rmse_mlp, 'mae_mlp': mae_mlp, 'r2_mlp': r2_mlp,
        'accuracy_lr': accuracy_lr, 'accuracy_mlp': accuracy_mlp,
        'y_pred_class_lr': y_pred_class_lr, 'y_pred_class_mlp': y_pred_class_mlp
    }

# --------------------------
# 5. MOTOR DO CHATBOT 
# --------------------------

BD = []
TOKENREMOVER = []
TOKENVALOR = [[{"PARAMETRO": "", "VALOR": 0}]]
nTokenValor = 0

def ehNumero(st):
    try:
        vl = float(st)
        return True, vl
    except:
        return False, 0
def isNumero(st):
    try:
        if st.isdigit():
            vl = float(st)
            return True, vl
        else:
            return False, 0
    except:
        return False, 0

def regrasPragmaticas(regra):
    regra = float(regra if isinstance(regra, (int, float, str)) and str(regra).replace('.', '', 1).isdigit() else regra)
    if regra == 1.0:
        zerarTokenValor(TOKENVALOR)
        print("\nTODOS OS VALORES FORAM ZERADOS")
        return 1

    if regra == 2.0:
        print("\n=== PREVISAO DE DESEMPENHO ESTUDANTIL ===")
        texto = input("Digite os dados do aluno (ex: G1=10 G2=9 studytime=2 absences=3 age=17 sex=M): ").upper()
        pairs = parse_pairs_from_text(texto)
        if not pairs:
            print("Formato invalido. Exemplo: PREVER G1=10 G2=9 studytime=2")
            return -1
        x_row = build_input_row_from_pairs(pairs)
        x_scaled = scaler.transform(x_row)
        pred_lr = lr_model.predict(x_scaled)[0]
        pred_mlp = mlp_model.predict(x_scaled)[0]
        status_lr = "Aprovado" if pred_lr >= 10 else "Reprovado"
        status_mlp = "Aprovado" if pred_mlp >= 10 else "Reprovado"
        print(f"\nPrevisao (Regressao Linear): {pred_lr:.2f} -> {status_lr}")
        print(f"Previsao (Rede Neural)     : {pred_mlp:.2f} -> {status_mlp}\n")
        return 2

    return -1


# --------------------------
# FUNÇÕES AUXILIARES DO MOTOR
# --------------------------

def zerarTokenValor(tkvl):
    for pos in tkvl:
        pos[0]["VALOR"] = 0

def consultarTokenValor(tkvl, parametro):
    for pos in tkvl:
        if parametro == pos[0]["PARAMETRO"]:
            return True, pos[0]["VALOR"]
    return False, 0

def arquivoTokenValorLer(nomeArquivo):
    TKVL = []
    cont = 0
    if not os.path.exists(nomeArquivo + '.txt'):
        return cont, TKVL
    with open(nomeArquivo + '.txt', 'r', encoding='utf-8') as arquivo:
        while True:
            vl = arquivo.readline().split("\n")[0]
            if vl == "":
                break
            TKVL.append([{"PARAMETRO": vl, "VALOR": 0}])
            cont += 1
    return cont, TKVL

def SepararToken(frase):
    return frase.split(" ")

def arquivoTokenRemoverLer(nomeArquivo):
    bd = []
    if not os.path.exists(nomeArquivo + '.txt'):
        return bd
    with open(nomeArquivo + '.txt', 'r', encoding='utf-8') as arquivo:
        while True:
            vl = arquivo.readline().split("\n")[0]
            if vl == "":
                break
            bd.append(vl)
    return bd

def removerTokenFrase(tkrmv, frase):
    lst = ""
    auxFrase = frase.split(" ")
    for lt in auxFrase:
        flag = 0
        for tk in tkrmv:
            if lt == tk:
                flag = 1
        if flag == 0 and len(lst) > 0:
            lst += " " + lt
        elif flag == 0:
            lst = lt
    return lst

def metchingToken(frase, token):
    total = 0
    token2 = frase.split(" ")
    for i in token:
        for j in token2:
            if i == j:
                total += 1
    return total

def arquivoIntentDialogLer(nomeArquivo, tkrmv):
    bd = []
    if not os.path.exists(nomeArquivo + '.txt'):
        return bd
    with open(nomeArquivo + '.txt', 'r', encoding='utf-8') as arquivo:
        while True:
            vl = arquivo.readline()
            if not vl:
                break
            vl = vl.strip()
            if vl == "$" or vl == "":
                continue
            try:
                regra = int(vl)
            except ValueError:
                continue

            pergunta = []
            while True:
                aux = arquivo.readline()
                if not aux:
                    break
                aux = aux.strip()
                if aux == "$":
                    break
                aux = removerTokenFrase(tkrmv, aux)
                pergunta.append(aux)

            resposta = []
            while True:
                aux = arquivo.readline()
                if not aux:
                    break
                aux = aux.strip()
                if aux == "$":
                    break
                resposta.append(aux)

            tam = len(pergunta)
            aux = [0] * tam
            bd.append([{"REGRA": regra, "PERGUNTA": pergunta,
                        "RESPOSTA": resposta, "OCORRENCIAS": aux,
                        "PERCENTUAL": aux}])
    return bd

def zerarMetricas(bd):
    for i in bd:
        tam = max(len(i[0]["PERGUNTA"]), len(i[0]["RESPOSTA"]))
        aux = [0] * tam
        i[0]["OCORRENCIAS"] = aux
        i[0]["PERCENTUAL"] = aux

def InferenciaPergunta(bd, tkrmv, pergunta):
    zerarMetricas(bd)
    tokenPergunta = removerTokenFrase(tkrmv, pergunta).split(" ")

    for iBD in bd:
        pAux = iBD[0]["PERGUNTA"]
        tamPerg = []
        for pos, p in enumerate(pAux):
            vm = metchingToken(p, tokenPergunta)
            iBD[0]["OCORRENCIAS"][pos] += vm
            tamPerg.append(len(p.split(" ")))
        for pos, i in enumerate(pAux):
            denom = tamPerg[pos] if tamPerg[pos] > 0 else 1
            iBD[0]["PERCENTUAL"][pos] = iBD[0]["OCORRENCIAS"][pos] / denom
    melhor_regra = 0
    maior_ocorrencia = -1

    for pos, regra in enumerate(bd):
        max_ocorrencia_regra = max(regra[0]["OCORRENCIAS"]) if regra[0]["OCORRENCIAS"] else 0
        print(f"Regra {pos}: {regra[0]['PERGUNTA']} -> Ocorrencias: {regra[0]['OCORRENCIAS']}")
        if max_ocorrencia_regra > maior_ocorrencia:
            maior_ocorrencia = max_ocorrencia_regra
            melhor_regra = pos
            print(f"↳ NOVA MELHOR REGRA: {pos} com {max_ocorrencia_regra} ocorrencias")
        elif max_ocorrencia_regra == maior_ocorrencia and max_ocorrencia_regra > 0:
            if random.random() > 0.5:
                melhor_regra = pos
                print(f"↳ EMPATE: Troca para regra {pos}")
    if maior_ocorrencia == 0:
        melhor_regra = 0
        print("↳ NENHUM MATCH: Usando regra 1 padrão")
    print(f" REGRA SELECIONADA: {melhor_regra}")
    tam = len(bd[melhor_regra][0]["RESPOSTA"]) if bd[melhor_regra][0]["RESPOSTA"] else 0
    resposta = bd[melhor_regra][0]["RESPOSTA"][random.randint(0, tam - 1)] if tam>0 else ""

    if resposta and len(resposta) > 0 and resposta[0] == "@":
        try:
            regra = float(resposta[1:])
            regrasPragmaticas(regra)
        except:
            pass
        return melhor_regra, resposta

    return melhor_regra, resposta

# --------------------------
# 6. PARSE E CONSTRUÇÃO DE LINHA DE ENTRADA 
# --------------------------
X_columns = None
medians = None
label_encoders = {}
status_encoder = None
scaler = None
lr_model = None
mlp_model = None

def parse_pairs_from_text(text):
    pairs = {}
    tokens = re.split(r'[,\s]+', text)
    for t in tokens:
        if '=' in t:
            k, v = t.split('=', 1)
            k = k.strip().lower()
            v = v.strip().strip("'\"")
            try:
                pairs[k] = float(v)
            except:
                pairs[k] = v
    return pairs

def build_input_row_from_pairs(pairs):
    row = []
    for col in X_columns:
        if col in pairs:
            val = pairs[col]
            if col in label_encoders and isinstance(val, str):
                le = label_encoders[col]
                try:
                    idx = list(le.classes_).index(val)
                    row.append(idx)
                except:
                    row.append(0)
            else:
                row.append(float(val))
        else:
            if col in label_encoders:
                row.append(0)
            else:
                row.append(float(medians[col]))
    return np.array(row).reshape(1, -1)

# --------------------------
# 7. FLUXO PRINCIPAL:
# --------------------------
if __name__ == '__main__':
    df = carregar_datasets()
    print("Shape do DataFrame Combinado:", df.shape)
    print("\nPrimeiras 5 linhas:")
    print(df.head())
    eda(df)
    df_processed, X, y_regression, y_classification, label_encoders, status_encoder = preprocess(df)
    X_columns = X.columns
    medians = X.median()
    X_train_scaled, X_test_scaled, y_train_reg, y_test_reg, y_train_cls, y_test_cls, scaler = split_and_scale(X, y_regression, y_classification)
    lr_model, mlp_model = treinar_modelos(X_train_scaled, y_train_reg)
    results = avaliar(lr_model, mlp_model, X_test_scaled, y_test_reg, y_test_cls, X_columns, status_encoder)

    print("\n=== VERIFICAÇÃO DOS DADOS ORIGINAIS ===")
    status_counts = df_processed['status'].value_counts()
    for status, count in status_counts.items():
        print(f"  {status}: {count} alunos ({count/len(df_processed)*100:.1f}%)")
    print(f"\nTotal de alunos: {len(df_processed)}")
    print(f"Nota mínima G3: {df_processed['G3'].min()}")
    print(f"Nota máxima G3: {df_processed['G3'].max()}")
    print(f"Nota média G3: {df_processed['G3'].mean():.2f}")

    # Carregar arquivos de configuração / tokens e iniciar chatbot
    TOKENREMOVER = arquivoTokenRemoverLer("TOKENREMOVER")
    BD = arquivoIntentDialogLer("BASECONHECIMENTO5", TOKENREMOVER)
    nTokenValor, TOKENVALOR = arquivoTokenValorLer("BASEPESQUISA1")

    print("\n=== CHATBOT DE PREVISAO ESCOLAR ===")
    print("Digite perguntas ou 'PREVER' para previsao personalizada. Digite 'SAIR' para encerrar.\n")

    while True:
        print("\n************************************************************")
        pergunta = input("DIGITE UMA PERGUNTA: ").strip().upper()
        if pergunta == "":
            print("Digite algo (ou 'SAIR' para terminar).")
            continue
        if "SAIR" in pergunta:
            print("Encerrando chatbot... Obrigado.")
            break

        pos, resposta = InferenciaPergunta(BD, TOKENREMOVER, pergunta)
        if pos < 0 or pos >= len(BD):
            print("\nERRO: Base de conhecimento vazia ou posicao invalida.")
            continue

        perguntas_relacionadas = BD[pos][0].get('PERGUNTA', [])
        respostas_relacionadas = BD[pos][0].get('RESPOSTA', [])
        percentual_relacionado = BD[pos][0].get('PERCENTUAL', [])

        print("\n=== RESULTADO DA INFERENCIA ===")
        print("-> INFERENCIA PERGUNTA (lista):", perguntas_relacionadas)
        print("-> INFERENCIA RESPOSTA (lista):", respostas_relacionadas)
        print("-> PERCENTUAIS (por pergunta):", percentual_relacionado)
        print("---------------------------------------------------")
        print("RESPOSTA FINAL: " + resposta)
