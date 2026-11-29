# RELATÓRIO – PROBLEMA 1: REDE ADALINE PARA CLASSIFICAÇÃO DE RETORNOS DE RADARES IONOSFÉRICOS

## 1. INTRODUÇÃO

Este relatório descreve a implementação de uma rede Adaline para classificar retornos de radar ionosférico do dataset Ionosphere (UCI Machine Learning Repository), coletado pelo radar Goose Bay (Labrador, Canadá). O conjunto possui 351 amostras, cada uma com 34 atributos contínuos, e um rótulo binário: good (+1), quando há estrutura ionosférica detectada, e bad (-1), quando não há. O dataset foi importado diretamente do repositório da UCI. A implementação usou Python, com pandas, scikit-learn e matplotlib.

## 2. TAREFA 1 – PREPARAÇÃO DOS DADOS

### 2.1 Carga e recodificação dos rótulos

O dataset foi carregado com formato (351, 35): 34 atributos mais o rótulo. Os rótulos foram recodificados para valores bipolares: good (g) = +1 e bad (b) = -1. A distribuição das classes é:

- Classe -1 (bad): 126 amostras
- Classe +1 (good): 225 amostras

Há um desbalanceamento moderado (cerca de 64% good e 36% bad). Por isso, a divisão treino/teste foi estratificada.

### 2.2 Valores ausentes e atributos constantes

- Valores ausentes encontrados: 0.
- Atributos constantes: foi identificado e removido o atributo de índice 1, cujo desvio padrão é zero. Ele não carrega informação discriminativa, pois tem o mesmo valor em todas as amostras.
- Formato após a remoção: (351, 33).

### 2.3 Normalização Z-score e justificativa algébrica

Os dados foram divididos em treino (280 amostras) e teste (71 amostras). Os atributos foram normalizados pelo Z-score. Após a normalização, o treino ficou com média ≈ 0 e desvio padrão ≈ 1.

**Justificativa da necessidade da normalização:**

A regra Delta (LMS) ajusta os pesos do modelo de forma iterativa para minimizar o erro quadrático médio entre o valor desejado e a saída calculada. Em termos algébricos, a curvatura dessa superfície de erro é constante e determinada diretamente pela matriz de covariância dos atributos de entrada. Para que o algoritmo de descida do gradiente convirja sem instabilidades, a taxa de aprendizado deve ser estritamente limitada pelo inverso do maior autovalor dessa matriz. Além disso, a velocidade de ajuste dos pesos em cada direção é proporcional ao respectivo autovalor. Como resultado, a eficiência global do treinamento depende da razão entre o maior e o menor autovalor, conhecida como número de condição.

- **Sem normalização:** Atributos com escalas numéricas muito altas geram autovalores máximos elevados, o que obriga o uso de uma taxa de aprendizado extremamente pequena para evitar que o algoritmo divirja. Em contrapartida, atributos em escalas pequenas geram autovalores baixos e, com uma taxa de aprendizado reduzida, seus respectivos pesos evoluem de forma muito lenta. Isso resulta em um número de condição elevado: a superfície de erro assume o formato de um vale estreito e alongado, provocando oscilações bruscas em uma direção e progresso quase estagnado na outra.
- **Com Z-score:** Como todos os atributos passam a ter variância unitária, a soma dos autovalores torna-se limitada e igual ao número total de atributos, o que permite controlar e prever com segurança o limite máximo para a taxa de aprendizado. Os autovalores ficam na mesma ordem de grandeza, reduzindo drasticamente o número de condição e fazendo com que todos os pesos convirjam em velocidades semelhantes. Adicionalmente, a centralização dos dados em média zero desacopla o ajuste do termo de viés (bias) em relação aos demais pesos.

Portanto, a normalização garante a estabilidade numérica da regra Delta e acelera significativamente a convergência do treinamento.

## 3. TAREFA 2 – TREINAMENTO DO ADALINE E ESTUDO DA TAXA DE APRENDIZADO

### 3.1 Configuração

O Adaline foi implementado com o `SGDClassifier` do scikit-learn, com perda quadrática, sem regularização e taxa de aprendizado constante. Esta configuração equivale à regra Delta. Os parâmetros foram:

- Divisão: 80% treino e 20% teste, estratificada.
- Número máximo de épocas fixo: N = 200.
- Taxas testadas: η ∈ {1e-4, 1e-3, 1e-2, 5e-2, 1e-1}.
- Em cada época, calculou-se o EQM (erro quadrático médio) sobre o conjunto de treino. Foram plotadas as curvas de EQM por época para cada η.

### 3.2 Resultados

EQM final após 200 épocas:

```
η = 0.0001 | EQM final = 0.3813
η = 0.001  | EQM final = 0.3724
η = 0.01   | EQM final = 0.4620
η = 0.05   | EQM final = 449438798569552350281728.0000
η = 0.1    | EQM final = 2487758446281782196174848.0000
```

> **[Figura 1]** Curva de Convergência da Rede Adaline por Taxa de Aprendizagem (EQM em escala log × época, para η = 0.0001, 0.001, 0.01, 0.05 e 0.1). As curvas de η = 0.05 e η = 0.1 ficam em torno de 10²⁴; as demais ficam próximas de 10⁰.

> **[Figura 2]** Curva de Convergência (Zoom nas Taxas Estáveis), para η = 0.0001, 0.001 e 0.01.

> **[Figura 3]** Curvas individuais de EQM por época para cada η (0.0001, 0.001, 0.01, 0.05 e 0.1).

Estatísticas das últimas 20 épocas:

```
η        EQM (últimas 20)    Oscilação (últimas 20)
0.0001   0.3821              0.00008
0.001    0.3724              0.00000
0.01     0.4620              0.00000

Melhor η (convergência suave e menor perda): 0.001
```

### 3.3 Análise

- **η = 0.05 e η = 0.1:** O erro quadrático médio explodiu e o algoritmo divergiu. Isso é coerente com o critério teórico de estabilidade: como esses valores ultrapassam o limite máximo suportado, os pesos passam a oscilar com amplitude crescente e o erro aumenta a cada época. Por isso, essas taxas foram descartadas.
- **η = 0.0001:** Converge de forma estável, porém lenta. Ao final do treinamento, o erro ainda é maior que o obtido com η = 0.001, e a pequena oscilação residual nas últimas épocas indica que a curva ainda não estabilizou totalmente.
- **η = 0.01:** Mantém-se estável, mas estaciona em um patamar de erro mais alto. Como a atualização dos pesos é estocástica e com passo constante, passos maiores fazem os pesos oscilarem ao redor do mínimo em vez de se aproximarem dele, elevando o erro médio de equilíbrio.
- **η = 0.001:** Obteve o menor erro final com oscilação nula nas últimas épocas, apresentando uma curva suave e totalmente estabilizada ao fim do treinamento.

**Conclusão:** O melhor valor foi η = 0.001, pois combina a convergência mais suave com a menor perda final.

## 4. TAREFA 3 – CLASSIFICAÇÃO DAS AMOSTRAS DE TESTE

O Adaline foi treinado com η = 0.001 e 200 épocas, e aplicado às 71 amostras de teste.

Matriz de confusão (linhas = classe real, colunas = classe prevista):

| Real \ Previsto | bad (-1) | good (+1) |
|-----------------|:--------:|:---------:|
| **bad (-1)**    | 20       | 5         |
| **good (+1)**   | 0        | 46        |

Métricas:

```
Acurácia global: 0.9296
Classe good (+1): precisão = 0.9020 | recall = 1.0000 | F1 = 0.9485
Classe bad (-1):  precisão = 1.0000 | recall = 0.8000 | F1 = 0.8889
```

O modelo apresentou um desempenho excelente, alcançando uma acurácia global alta de aproximadamente 0,9296. O recall da classe bad (0,80) ficou abaixo do recall perfeito da classe good (1,00), já que 5 amostras negativas foram classificadas incorretamente como positivas. Esse comportamento indica que o desbalanceamento dos dados influenciou levemente a fronteira de decisão, tornando o classificador mais propenso a acertar a classe majoritária.

## 5. TAREFA 4 – ERRO DE CLASSIFICAÇÃO MAIS CRÍTICO

O erro mais crítico é classificar como good um retorno que na verdade é bad. Em relação à classe bad, isso corresponde a um falso negativo. O sistema deve alertar justamente quando não há estrutura coerente. Se uma falha for classificada como "ionosfera normal", o alerta não é disparado e o sistema segue operando com dados e comunicações comprometidos (GPS, telecomunicações), de modo que o problema passa despercebido. O erro oposto (good classificado como bad) geraria apenas um custo operacional de verificação, e o sistema permaneceria em estado seguro. Portanto, em aplicações reais, é importante priorizar o recall da classe bad, mesmo que haja perda de precisão.

## 6. CONCLUSÃO

O pré-processamento (recodificação, remoção do atributo constante e normalização Z-score) foi essencial para a estabilidade da regra Delta. O estudo da taxa de aprendizado mostrou que valores altos (η ≥ 0.05) divergem, e que η = 0.001 oferece a convergência mais suave e o menor EQM. O modelo final foi avaliado no conjunto de teste, e a análise de criticidade indica que, em monitoramento ionosférico, o recall da classe bad deve ser priorizado.
