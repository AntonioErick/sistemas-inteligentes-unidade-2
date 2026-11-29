**RELATÓRIO \- PROBLEMA 2: REDE MLP PARA DETECÇÃO DE ATAQUES EM REDES DE COMPUTADORES** 

**1\. INTRODUÇÃO**

Este projeto tem como objetivo desenvolver uma rede neural Perceptron Multicamadas (MLP), utilizando a biblioteca PyTorch, para identificar possíveis ataques em redes de computadores. Para isso, foi utilizado o conjunto de dados NSL-KDD, que contém registros de conexões de rede classificadas entre conexões normais e diferentes tipos de ataques. O problema foi tratado como uma tarefa de classificação binária, na qual as conexões normais recebem o rótulo 0, enquanto qualquer tipo de ataque recebe o rótulo 1\. A implementação foi realizada utilizando Python, com o auxílio das bibliotecas Pandas, NumPy, Scikit-learn, Matplotlib e PyTorch.

**2\. PREPARAÇÃO DOS DADOS**

Inicialmente, foram carregados os arquivos KDDTrain+.txt e KDDTest+.txt, contendo, respectivamente, 125.973 e 22.544 registros. Cada registro apresenta 41 atributos relacionados às características de uma conexão de rede, além das colunas referentes ao tipo de ataque e ao nível de dificuldade. A coluna difficulty\_level foi removida, pois não é necessária para a classificação proposta. Em seguida, a coluna attack\_type foi transformada em um rótulo binário: conexões normais receberam o valor 0 e todas as demais receberam o valor 1\. Após essa transformação, a distribuição das classes ficou da seguinte maneira:

**Conjunto de treinamento:**

* Conexões normais: 67.343 registros.  
* Ataques: 58.630 registros.

**Conjunto de teste:**

* Conexões normais: 9.711 registros.  
* Ataques: 12.833 registros.

As três variáveis categóricas (protocol\_type, service e flag) foram transformadas utilizando a técnica One-Hot Encoding, permitindo que fossem representadas numericamente. Após essa transformação, o conjunto passou a apresentar 122 atributos. Posteriormente, o conjunto de treinamento foi dividido em duas partes: 80% destinados ao treinamento e 20% destinados à validação. Dessa forma, foram obtidos 100.778 registros para treinamento e 25.195 para validação. Por fim, foi aplicada a normalização Z-score utilizando a classe StandardScaler. As estatísticas de média e desvio padrão foram calculadas exclusivamente com os dados de treinamento e posteriormente aplicadas aos conjuntos de validação e teste.

**3\. IMPLEMENTAÇÃO DA REDE MLP**

A rede neural foi implementada utilizando a biblioteca PyTorch, por meio de uma classe denominada MLP, que herda de nn.Module. A arquitetura escolhida possui duas camadas ocultas, sendo a primeira composta por 64 neurônios e a segunda por 32 neurônios. Ambas utilizam a função de ativação ReLU, responsável por introduzir não linearidade no processamento da rede. A camada de saída possui apenas um neurônio, responsável por produzir o valor utilizado na classificação binária.

A arquitetura pode ser representada da seguinte maneira:

* Camada de entrada: 122 neurônios.  
* Primeira camada oculta: 64 neurônios, com ativação ReLU.  
* Segunda camada oculta: 32 neurônios, com ativação ReLU.  
* Camada de saída: 1 neurônio, sem função de ativação.

Para o treinamento, foi utilizado o otimizador Adam, com taxa de aprendizado de 0,001, e a função de perda BCEWithLogitsLoss, adequada para problemas de classificação binária. Os dados foram organizados utilizando TensorDataset e DataLoader, com tamanho de mini-batch igual a 256, conforme solicitado no enunciado.

**4\. TREINAMENTO E MONITORAMENTO**

O treinamento foi configurado para executar até 50 épocas, registrando a perda (loss) dos conjuntos de treinamento e validação a cada época. Durante o processo, foi utilizado o mecanismo Early Stopping, configurado com paciência de 7 épocas. Essa técnica permite interromper o treinamento quando a perda de validação deixa de apresentar melhorias durante um determinado número de épocas consecutivas. Os resultados demonstraram uma redução significativa da perda durante as primeiras épocas. A loss de treinamento começou em 0,1095 e apresentou redução progressiva, enquanto a loss de validação começou em 0,0419. A menor perda de validação registrada foi de aproximadamente 0,0144, alcançada na 13ª época.

O treinamento foi interrompido na 20ª época pelo mecanismo Early Stopping, pois não foram observadas novas melhorias na validação durante sete épocas consecutivas. Ao final, foram recuperados os pesos correspondentes ao melhor desempenho de validação. A análise das curvas de aprendizagem permite observar que a rede conseguiu aprender os padrões presentes nos dados. Entretanto, a partir de determinadas épocas, a perda de treinamento continuou diminuindo enquanto a perda de validação apresentou pequenas oscilações, indicando possível início de sobreajuste (overfitting). Dessa forma, o Early Stopping foi importante para evitar a continuidade desnecessária do treinamento e preservar os pesos que apresentaram o melhor resultado na validação.

**5\. AVALIAÇÃO DO MODELO**

Após o treinamento, o modelo foi avaliado utilizando o conjunto de teste KDDTest+.txt, que não participou do processo de ajuste dos pesos da rede. Para realizar as classificações, foi aplicada a função Sigmoid sobre as saídas da rede, convertendo os valores em probabilidades. Em seguida, foi utilizado o limiar de 0,5: valores iguais ou superiores a esse limite foram classificados como ataques (1), enquanto valores inferiores foram classificados como conexões normais (0). A avaliação foi realizada por meio da matriz de confusão e das métricas de acurácia, precisão, recall e F1-score.

**5.1 Matriz de confusão**

![image1](image1.png)

A partir desses resultados, foram identificadas as seguintes classificações:

* Verdadeiros negativos (TN): 9.013 conexões normais identificadas corretamente.  
* Falsos positivos (FP): 698 conexões normais classificadas incorretamente como ataques.  
* Falsos negativos (FN): 3.899 ataques classificados incorretamente como conexões normais.  
* Verdadeiros positivos (TP): 8.934 ataques identificados corretamente.

**5.2 Métricas de avaliação**

Os resultados obtidos no conjunto de teste foram:

![image2](image2.png)

**Acurácia:** representa a proporção de classificações realizadas corretamente pelo modelo. O resultado de 79,61% indica que aproximadamente 79,61% das conexões foram classificadas corretamente.

**Precisão:** representa a proporção de conexões classificadas como ataques que realmente eram ataques. O resultado de 92,75% demonstra que o modelo apresenta uma alta confiabilidade quando identifica uma conexão como maliciosa.

**Recall:** representa a capacidade do modelo de identificar os ataques existentes no conjunto de teste. O resultado de 69,62% indica que o modelo conseguiu identificar aproximadamente 69,62% dos ataques presentes nos dados.

**F1-score:** representa o equilíbrio entre precisão e recall. O resultado de 79,54% demonstra o desempenho conjunto dessas duas métricas.

Os resultados mostram que o modelo apresenta uma precisão elevada, porém seu recall é consideravelmente menor. Isso significa que, embora a maioria das conexões classificadas como ataques realmente corresponda a ataques, uma quantidade significativa de ameaças não foi identificada.

**6\. ANÁLISE DOS FALSOS POSITIVOS E FALSOS NEGATIVOS**

Em um Sistema de Detecção de Intrusão (IDS), o falso negativo geralmente representa o erro mais crítico, pois ocorre quando uma conexão maliciosa é classificada como normal. Esse tipo de erro permite que atividades maliciosas passem despercebidas pelo sistema, podendo resultar em invasões, roubo de informações e comprometimento da infraestrutura de rede. Por outro lado, o falso positivo ocorre quando uma conexão legítima é identificada incorretamente como um ataque. Esse erro normalmente provoca alertas desnecessários e aumenta o trabalho dos responsáveis pelo monitoramento da segurança.

Uma maneira de reduzir os falsos negativos seria diminuir o limiar de decisão utilizado na classificação. Atualmente, o modelo utiliza o valor de 0,5. Ao diminuir esse limite, mais conexões seriam classificadas como ataques, aumentando a possibilidade de identificar ameaças que anteriormente seriam classificadas como normais. Entretanto, essa alteração também poderia aumentar a quantidade de falsos positivos, tornando necessário encontrar um equilíbrio entre a identificação de ataques e a geração de alertas incorretos.

Dessa forma, em um ambiente real de detecção de intrusão, seria interessante priorizar um recall elevado, considerando que deixar um ataque passar despercebido pode representar um risco significativo para a segurança da rede.

**7\. CONCLUSÃO**

O projeto implementou uma rede neural MLP em PyTorch (camadas de 64 e 32 neurônios) usando o conjunto NSL-KDD para detectar ataques de rede, utilizando o mecanismo Early Stopping para otimizar o treinamento. O modelo alcançou 79,61% de acurácia e 92,75% de precisão, mas o recall de 69,62% revelou dificuldades para identificar todos os ataques, gerando falsos negativos e reforçando a necessidade de avaliar métricas além da acurácia. Conclui-se que a rede é capaz de classificar conexões, embora ainda exija ajustes de hiperparâmetros, novas arquiteturas e calibração dos limiares de decisão para melhorar seus resultados.
