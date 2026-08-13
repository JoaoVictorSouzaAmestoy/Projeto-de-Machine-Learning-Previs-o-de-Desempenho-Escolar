# Sistema de Previsão de Desempenho Escolar com Chatbot

Projeto acadêmico de Ciência da Computação desenvolvido para estudar, na prática, um pipeline de Machine Learning aplicado à previsão do desempenho escolar, integrado a um chatbot baseado em regras e correspondência de tokens.

O projeto combina duas bases de desempenho estudantil, realiza análise exploratória, engenharia de atributos, codificação de variáveis categóricas, normalização, treinamento de modelos de regressão e avaliação dos resultados. Ao final, o sistema permite executar uma previsão personalizada a partir de dados informados pelo usuário por meio do chatbot.

> **Status:** projeto acadêmico concluído em sua versão original e utilizado como base para uma futura evolução em direção a aplicações mais amplas de Inteligência Artificial e agentes com ferramentas.

## Visão geral

O sistema foi desenvolvido para responder perguntas sobre o problema de previsão escolar e, quando solicitado, receber dados de um aluno e gerar uma estimativa da nota final usando dois modelos diferentes.

O fluxo principal é:

```text
student-mat.csv ─┐
                 ├─> combinação das bases
student-por.csv ─┘
                       ↓
              análise exploratória
                       ↓
              pré-processamento
                       ↓
          engenharia de atributos
                       ↓
            codificação + escala
                       ↓
             divisão treino/teste
                       ↓
        ┌──────────────┴──────────────┐
        ↓                             ↓
 Regressão Linear              Rede Neural (MLP)
        │                             │
        └──────────────┬──────────────┘
                       ↓
                 avaliação
                       ↓
                   chatbot
                       ↓
             previsão personalizada
```

## Dados utilizados

O projeto utiliza duas bases CSV:

- `student-mat.csv` — 395 registros e 33 colunas originais.
- `student-por.csv` — 649 registros e 33 colunas originais.

As duas bases são combinadas pelo código em um único DataFrame. Após a inclusão de atributos derivados e de controle, o DataFrame final utilizado pelo pipeline possui **1.044 registros e 39 colunas**.

## Machine Learning

### Preparação dos dados

O código realiza:

- carregamento das duas bases CSV;
- combinação das bases;
- criação da variável `status`, com `Aprovado` para `G3 >= 10` e `Reprovado` para `G3 < 10`;
- criação de `avg_G1_G2` como média das notas G1 e G2;
- criação de `total_failures`;
- criação de `study_absence_ratio`;
- identificação das variáveis numéricas e categóricas;
- codificação das variáveis categóricas com `LabelEncoder`;
- normalização das variáveis com `StandardScaler`.

O conjunto final de entrada possui **18 features numéricas** utilizadas pelos modelos.

### Modelos treinados

Foram utilizados dois modelos de regressão:

1. **Regressão Linear** — usada como modelo mais simples e interpretável.
2. **MLPRegressor** — rede neural multicamada com duas camadas ocultas de 100 e 50 neurônios, função de ativação ReLU, otimizador Adam, `max_iter=1000` e `early_stopping=True`.

O conjunto foi dividido em **70% para treinamento e 30% para teste**, utilizando `random_state=42`.

## Resultados

Os resultados abaixo foram recalculados diretamente a partir do código e das bases presentes neste repositório.

| Métrica | Regressão Linear | Rede Neural (MLP) |
|---|---:|---:|
| RMSE | 1.6785 | 2.0196 |
| MAE | 1.0027 | 1.4148 |
| R² | 0.8101 | 0.7251 |
| Acurácia após conversão para aprovado/reprovado | 88.22% | 84.39% |

Neste conjunto e nessa configuração experimental, a **Regressão Linear apresentou melhor desempenho nas quatro métricas avaliadas**.

É importante distinguir `R²` de acurácia: `R²` mede a proporção da variabilidade da nota final explicada pelo modelo de regressão; a acurácia foi calculada separadamente depois que a nota prevista foi convertida para as classes `Aprovado`/`Reprovado` usando o limiar 10.

## Chatbot

O chatbot da versão original não utiliza um modelo generativo/LLM. Ele foi construído como um motor de diálogo baseado em regras, arquivo de conhecimento e correspondência de tokens.

A base `BASECONHECIMENTO5.txt` contém regras com:

- perguntas ou frases relacionadas;
- respostas possíveis;
- chamadas para ações específicas, como iniciar uma previsão personalizada.

O sistema ainda utiliza `TOKENREMOVER.txt` para remover palavras comuns antes do matching e `BASEPESQUISA1.txt` para carregar parâmetros utilizados pelo sistema.

O mecanismo de inferência calcula ocorrências de tokens entre a pergunta do usuário e as frases cadastradas, selecionando a regra com maior correspondência.

### Exemplo de interação

```text
Usuário:
PREVER

Sistema:
Digite os dados do aluno.

Exemplo:
G1=10 G2=8 STUDYTIME=3 ABSENCES=4 AGE=16 SEX=F

Resultado:
Previsão da Regressão Linear -> nota estimada + status
Previsão da Rede Neural     -> nota estimada + status
```

## Estrutura dos arquivos

```text
.
├── Codigo do projeto Final.py
├── student-mat.csv
├── student-por.csv
├── BASECONHECIMENTO5.txt
├── BASEPESQUISA1.txt
└── TOKENREMOVER.txt
```

## Tecnologias

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Machine Learning
- CSV
- Processamento de linguagem baseado em regras/tokens

## Como executar

1. Instale Python 3.
2. Instale as dependências:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Mantenha os arquivos `.csv` e `.txt` no mesmo diretório do script.
4. Execute:

```bash
python "Codigo do projeto Final.py"
```

O programa executa primeiro o pipeline de análise e treinamento e, depois, inicia o chatbot no terminal.

## Limitações da versão original

Esta versão foi construída com objetivo acadêmico e experimental. Entre as principais limitações estão:

- o chatbot utiliza matching de tokens, não um LLM;
- o pipeline treina os modelos durante a execução do programa;
- os artefatos dos modelos não são persistidos em arquivos separados;
- a validação experimental ainda pode ser ampliada com técnicas como cross-validation e tuning de hiperparâmetros;
- a classificação de aprovado/reprovado é derivada da previsão de regressão, em vez de utilizar um classificador dedicado;
- o código concentra várias responsabilidades em um único script.

## Evolução planejada

Este projeto será utilizado como base de estudo para uma evolução em direção a uma aplicação de IA mais geral.

A intenção é preservar a experiência adquirida com dados, Machine Learning e o chatbot e, progressivamente, explorar:

- APIs de modelos de linguagem;
- structured output;
- tool calling;
- RAG;
- memória;
- AI Agents;
- integração com Excel, PDF e outros arquivos;
- pesquisa na web;
- execução e validação de código;
- automação de tarefas;
- integração com bancos de dados;
- utilização do próprio modelo de Machine Learning como uma ferramenta do agente.

A proposta não é substituir o projeto original, mas **evoluí-lo de uma aplicação específica de previsão escolar para uma arquitetura de assistente de IA capaz de utilizar diferentes ferramentas**.

## Contexto acadêmico

Projeto desenvolvido durante a graduação em Ciência da Computação como estudo prático de Machine Learning, análise de dados e desenvolvimento de um sistema de interação baseado em regras.

## Autor

**João Victor Souza Amestoy**

- GitHub: [https://github.com/JoaoVictorSouzaAmestoy]
- LinkedIn: [https://www.linkedin.com/in/jo%C3%A3o-victor-souza-amestoy-013995240/]
