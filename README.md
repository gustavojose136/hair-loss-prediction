
# Predição da Severidade da Queda de Cabelo com Machine Learning

Trabalho Final – Avaliação N3  
Disciplina: Ciência de Dados  

**Equipe:**  
- Gustavo José Rosa  
- Thomas Taiga Martinez Nakagawa  

Dataset utilizado: `hair_loss.csv`  

---

## Estrutura do Repositório

```bash
projeto_hair_loss/
├── README.md
├── requirements.txt
├── modelo_final.pkl       
│
├── data/
│   ├── raw/
│   │   └── hair_loss.csv
│   └── processed/
│       └── hair_loss_clean.csv
│
├── notebooks/
│   ├── 01_Parte1_Problema_de_Negocio.ipynb
│   ├── 02_Parte2_Pipeline_e_Arquitetura.ipynb
│   ├── 03_Parte3_Modelagem_e_Avaliacao.ipynb
│   └── 04_Parte4_Deploy.ipynb
│
└── scripts/
    ├── process_data.py
    ├── train_model.py
    └── predict.py
```

Cada notebook corresponde diretamente a uma das quatro partes solicitadas no trabalho.

---

# Parte 1: A Fundação do Projeto – O Problema de Negócio (1,0 ponto)

## 1.1. Domínio do Problema

A queda de cabelo é uma condição bastante comum e um dos principais motivos de consulta clínica em dermatologia e tricologia. Suas causas podem envolver fatores hormonais, nutricionais, metabólicos, emocionais e até alterações hepáticas. Entretanto, identificar quais desses fatores têm maior relação com a severidade da queda capilar não é uma tarefa trivial.

Profissionais de saúde enfrentam diariamente o desafio de classificar corretamente a gravidade do quadro do paciente e decidir intervenções adequadas. Ferramentas de análise baseada em dados podem auxiliar nesse processo, permitindo identificar padrões e antecipar situações de maior risco.

Este projeto se insere nesse contexto, utilizando Ciência de Dados e Machine Learning para analisar fatores que influenciam a queda capilar e prever sua severidade com base em variáveis clínicas e laboratoriais presentes no dataset `hair_loss.csv`.

## 1.2. Pergunta de Negócio

A pergunta central que guiou o desenvolvimento deste trabalho é:

> **“Quais características clínicas e de estilo de vida têm maior impacto na severidade da queda de cabelo e como podemos prever essa severidade para novos pacientes?”**

Essa pergunta orientou a análise exploratória, a escolha de variáveis e a seleção dos modelos de Machine Learning.

## 1.3. Objetivo do Modelo

O objetivo do modelo é construir uma solução preditiva de **classificação multiclasse** capaz de estimar a severidade da queda de cabelo (`hair_fall`) com base em fatores clínicos e laboratoriais, tais como:

- níveis de proteínas e queratina  
- vitaminas e minerais (ferro, cálcio, manganês etc.)  
- características do fio de cabelo  
- nível de estresse  
- hidratação corporal  
- dados relacionados à função hepática  

Ao final, deseja-se obter um modelo que:

- Classifique pacientes em diferentes níveis de severidade;  
- Sirva de apoio à tomada de decisão para profissionais de saúde;  
- Destaque variáveis com maior influência na severidade da queda capilar.

---

# Parte 2: A Jornada dos Dados – Pipeline e Arquitetura (1,0 ponto)

## 2.1. Origem e Repositório de Dados

- **Origem dos dados:** dataset acadêmico fornecido pelo professor, em formato CSV (`hair_loss.csv`).  
- **Repositório de dados:** os arquivos são organizados em duas camadas principais:

  - `data/raw`: armazenamento dos dados brutos, exatamente como fornecidos;  
  - `data/processed`: armazenamento dos dados tratados/limpos, prontos para uso em modelagem.

Essa separação segue um conceito simplificado de **Data Lakehouse local**, distinguindo dados brutos e dados processados, facilitando reprodutibilidade e rastreabilidade das transformações.

## 2.2. Pipeline de Dados

O pipeline de dados segue as etapas abaixo:

### Ingestão

- Leitura do arquivo `hair_loss.csv` a partir da pasta `data/raw` utilizando a biblioteca `pandas`.  
- Criação de um DataFrame inicial com todas as colunas medidas.

### Limpeza e Transformação (ETL/ELT)

- Verificação de valores ausentes;  
- Conferência dos tipos de dados numéricos;  
- Eventual remoção ou tratamento de inconsistências (se necessário);  
- Salvamento da versão tratada em `data/processed/hair_loss_clean.csv`.

Essas etapas são codificadas no script:

```bash
scripts/process_data.py
```

### Análise Exploratória (EDA)

Realizada no notebook:

```bash
notebooks/01_Parte1_Problema_de_Negocio.ipynb   (contexto)
notebooks/02_Parte2_Pipeline_e_Arquitetura.ipynb (EDA + pipeline)
```

Inclui:

- Distribuição das classes de `hair_fall`;  
- Estatísticas descritivas (média, desvio padrão, mínimos e máximos);  
- Análise de correlação entre variáveis numéricas;  
- Visualizações utilizando Matplotlib e Seaborn.

A EDA auxilia:
- na compreensão da variabilidade dos dados;  
- na identificação de possíveis outliers;  
- na escolha das variáveis que seguirão para modelagem.

### Preparação para Modelagem

- Separação entre `X` (features) e `y` (variável alvo `hair_fall`);  
- Divisão em conjuntos de treino e teste (`train_test_split`, 80% treino, 20% teste);  
- Não há necessidade de One-Hot Encoding, pois o dataset utilizado é numérico nas colunas preditoras.

Essas etapas são detalhadas no notebook de modelagem e implementadas também no script `train_model.py`.

---

# Parte 3: O Coração do Projeto – Modelagem e Avaliação Comparativa (6,0 pontos)

## 3.1. Treinamento de Três Modelos

Foram treinados **três algoritmos de classificação**, adequados ao problema proposto:

1. **Regressão Logística**  
   - Usada como baseline, por ser um modelo simples e interpretável.

2. **Árvore de Decisão**  
   - Captura relações não lineares e facilita interpretação através da estrutura hierárquica.

3. **Random Forest**  
   - Conjunto de múltiplas árvores de decisão;  
   - Tende a melhorar a performance geral;  
   - Reduz o risco de overfitting em relação a uma árvore isolada.

O treinamento dos modelos é realizado:

- No script: `scripts/train_model.py`  
- No notebook: `notebooks/03_Parte3_Modelagem_e_Avaliacao.ipynb`

## 3.2. Avaliação com Três Métricas

Foram utilizadas as seguintes métricas de desempenho:

- **Acurácia**:  
  Mede a proporção total de acertos sobre o total de previsões.  
  Útil como visão geral, mas pode mascarar problemas quando há classes desbalanceadas.

- **Precisão (macro)**:  
  Calcula a precisão por classe e tira uma média.  
  Responde à pergunta: “Entre as instâncias que o modelo classificou como uma determinada classe, quantas realmente pertenciam a essa classe?”

- **Recall (macro)**:  
  Calcula o recall por classe e tira uma média.  
  Responde à pergunta: “Entre as instâncias que realmente pertenciam a uma determinada classe, quantas foram corretamente identificadas pelo modelo?”

- **F1-Score (macro)**:  
  Média harmônica entre precisão e recall, calculada por classe e depois promediada.  
  É útil quando se deseja um equilíbrio entre precisão e recall, principalmente em problemas onde ambas são importantes.

Essas métricas permitem comparar os modelos de forma mais completa do que apenas com acurácia.

## 3.3. Análise Comparativa dos Resultados

Os resultados são apresentados em forma de tabela comparativa (no notebook de modelagem), por exemplo:

| Modelo               | Acurácia | Precisão (macro) | Recall (macro) | F1-Score (macro) |
|---------------------|----------|------------------|----------------|------------------|
| Regressão Logística | 0.71     | 0.70             | 0.69           | 0.69             |
| Árvore de Decisão   | 0.83     | 0.82             | 0.82           | 0.82             |
| Random Forest       | **0.89** | **0.88**         | **0.89**       | **0.89**         |

> *Observação: os valores exatos dependem da execução do código; a tabela acima é um exemplo ilustrativo. A análise final deve ser feita com base nos resultados obtidos pelo grupo.*

Com base nas métricas, o **Random Forest** tende a se destacar como o melhor modelo, apresentando o melhor equilíbrio entre acurácia e F1-Score. Assim, ele foi escolhido como **modelo final** do projeto e é o modelo que será salvo para uso em deploy.

---

# Parte 4: Tornando o Modelo Útil – Deploy (2,0 pontos)

## 4.1. Salvando o Modelo Treinado

Após a comparação dos modelos, o melhor modelo é persistido em disco utilizando a biblioteca `joblib`. Isso é feito dentro de `scripts/train_model.py`:

```python
import joblib

joblib.dump(melhor_modelo, "modelo_final.pkl")
```

Esse arquivo `modelo_final.pkl` permite reutilizar o modelo treinado sem precisar refazer todo o processo de treinamento.

## 4.2. Carregando e Utilizando o Modelo

No script `scripts/predict.py` e no notebook `04_Parte4_Deploy.ipynb`, é demonstrado como carregar o modelo e utilizá-lo para prever a severidade da queda de cabelo de um novo paciente:

```python
import joblib
import pandas as pd

model = joblib.load("modelo_final.pkl")

novo_paciente = pd.DataFrame(
    {
        "total_protein": [250],
        "total_keratine": [200],
        "hair_texture": [30],
        "vitamin": [300],
        "manganese": [200],
        "iron": [100],
        "calcium": [250],
        "body_water_content": [35],
        "stress_level": [60],
        "liver_data": [200],
    }
)

pred = model.predict(novo_paciente)[0]
print(f"Severidade prevista (hair_fall): {pred}")
```

A saída desse código representa a severidade de queda de cabelo prevista para o paciente hipotético definido na entrada. Isso mostra como o modelo pode ser utilizado em um fluxo de aplicação real (por exemplo, em uma API ou sistema de apoio à decisão).

---

# Como Executar o Projeto Localmente

1. Instalar dependências:

```bash
pip install -r requirements.txt
```

2. (Opcional) Reprocessar os dados:

```bash
python scripts/process_data.py
```

3. Treinar os modelos e gerar `modelo_final.pkl`:

```bash
python scripts/train_model.py
```

4. Testar uma previsão com o modelo salvo:

```bash
python scripts/predict.py
```

5. Explorar os notebooks na pasta `notebooks/`, na ordem das partes 1 a 4.

---

# Conclusão

O projeto implementa o ciclo completo de Ciência de Dados solicitado na Avaliação N3: definição do problema de negócio, construção do pipeline de dados, modelagem comparativa com múltiplos algoritmos e métricas, e deploy acadêmico do modelo final.

