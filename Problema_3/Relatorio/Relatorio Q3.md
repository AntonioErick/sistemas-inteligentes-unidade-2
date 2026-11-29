**RELATÓRIO – CLASSIFICAÇÃO DE IMAGENS DE SATÉLITE UTILIZANDO REDES NEURAIS CONVOLUCIONAIS (CNN)**

**1\. INTRODUÇÃO**

Este rabalho tem como objetivo desenvolver e avaliar uma Rede Neural Convolucional (CNN) para realizar a classificação de imagens de satélite, utilizando o conjunto de dados EuroSAT RGB. O conjunto contém 27.000 imagens coloridas, com resolução de 64 × 64 pixels, distribuídas em 10 classes relacionadas ao uso e à cobertura do solo. A classificação de imagens de satélite possui aplicações importantes, como monitoramento ambiental, identificação de áreas urbanas, análise agrícola e acompanhamento de mudanças na cobertura terrestre. Para a realização do experimento, foram desenvolvidos dois modelos de CNN com a mesma arquitetura. O primeiro foi treinado sem técnicas de aumento de dados (*Data Augmentation*), enquanto o segundo utilizou transformações aleatórias nas imagens durante o treinamento. Dessa forma, foi possível comparar o desempenho dos modelos e analisar os efeitos do aumento de dados na capacidade de classificação.

**2\. CARREGAMENTO E ANÁLISE DO CONJUNTO DE DADOS**

O conjunto de dados EuroSAT RGB foi carregado diretamente pela biblioteca Torchvision, utilizando o recurso de download automático. O conjunto possui 27.000 imagens, distribuídas entre 10 classes. Cada imagem apresenta três canais de cores (RGB) e resolução de 64 × 64 pixels. As classes disponíveis e suas respectivas quantidades de imagens são:

![image1](image1.png)

Observa-se que o conjunto de dados não possui uma distribuição perfeitamente equilibrada entre as classes. A classe Pasture apresenta a menor quantidade de imagens, com 2.000 exemplos, enquanto AnnualCrop, Forest, HerbaceousVegetation, Residential e SeaLake possuem 3.000 imagens cada. Apesar dessa diferença, a distribuição não apresenta um desequilíbrio muito acentuado. Além disso, foi utilizada a divisão estratificada dos dados, permitindo preservar aproximadamente a proporção de cada classe nos conjuntos de treinamento, validação e teste. Também foram exibidas cinco imagens de cada classe, permitindo observar visualmente as características das diferentes categorias e identificar possíveis semelhanças entre elas.

**3\. PRÉ-PROCESSAMENTO DOS DADOS**

Após o carregamento, o conjunto de dados foi dividido em três subconjuntos, utilizando a função train\_test\_split da biblioteca Scikit-learn, com estratificação e semente aleatória fixa.

A divisão foi realizada da seguinte maneira:

![image2](image2.png)

O conjunto de treinamento foi utilizado para ajustar os parâmetros da rede neural. O conjunto de validação foi utilizado para acompanhar o desempenho durante o treinamento e selecionar os melhores pesos do modelo. Por fim, o conjunto de teste foi reservado para avaliar o desempenho final dos modelos com imagens que não participaram do treinamento. As imagens foram convertidas em tensores e normalizadas utilizando a técnica Z-score. Para isso, foram calculadas a média e o desvio padrão de cada canal RGB exclusivamente a partir das imagens do conjunto de treinamento. Os valores obtidos foram:

![image3](image3.png)

A normalização foi aplicada aos três conjuntos de dados utilizando os mesmos valores calculados no treinamento. Esse procedimento permite padronizar os valores dos pixels e evita que informações dos conjuntos de validação e teste influenciem o cálculo dos parâmetros de normalização.

**4\. DESENVOLVIMENTO DA ARQUITETURA CNN**

Foi desenvolvida uma Rede Neural Convolucional composta por três camadas convolucionais, responsáveis por extrair características relevantes das imagens.

A arquitetura utilizada apresenta a seguinte estrutura:

* Primeira camada convolucional: 32 filtros de tamanho 3 × 3\.  
* Segunda camada convolucional: 64 filtros de tamanho 3 × 3\.  
* Terceira camada convolucional: 128 filtros de tamanho 3 × 3\.

Todas as camadas convolucionais utilizam stride igual a 1, padding igual a 1 e função de ativação ReLU. Após cada camada convolucional, foi aplicada uma operação de MaxPooling de tamanho 2 × 2, responsável por reduzir as dimensões espaciais das imagens. Considerando a resolução inicial de 64 × 64 pixels, as dimensões espaciais são reduzidas progressivamente para 32 × 32, 16 × 16 e, finalmente, 8 × 8 pixels. Após as camadas convolucionais, os dados são convertidos em um vetor unidimensional por meio da operação Flatten. Em seguida, são encaminhados para uma camada totalmente conectada com 128 neurônios e função de ativação ReLU. A camada de saída possui 10 neurônios, correspondentes às 10 classes do conjunto EuroSAT. Não foi aplicada a função Softmax diretamente na saída da rede, pois a função de perda CrossEntropyLoss já realiza internamente o tratamento necessário dos logits. Para o treinamento, foram utilizados o otimizador Adam, com taxa de aprendizado de 0,001, e a função de perda CrossEntropyLoss. O tamanho do lote (*batch size*) foi definido como 64 imagens.

**5\. TREINAMENTO DO PRIMEIRA MODELO – SEM DATA AUGMENTATION**

O modelo foi treinado sem a utilização de técnicas de aumento de dados. Foram estabelecidas até 30 épocas de treinamento, com acompanhamento das métricas de perda e acurácia nos conjuntos de treinamento e validação. Também foi utilizado o Early Stopping, com paciência de cinco épocas, responsável por interromper o treinamento quando a perda de validação deixa de apresentar melhora durante cinco épocas consecutivas. Os pesos correspondentes à menor perda de validação são armazenados para posterior avaliação. Durante o treinamento, observou-se uma redução progressiva da perda no conjunto de treinamento, acompanhada pelo aumento da acurácia. Na quarta época, o modelo alcançou sua menor perda de validação, com valor de aproximadamente 0,3513.

![image4](image4.png)

Embora o treinamento tenha continuado após essa época, a perda de validação não apresentou uma melhora suficiente para superar o melhor resultado anterior. Dessa forma, o mecanismo de Early Stopping interrompeu o treinamento na nona época. O modelo selecionado correspondeu à quarta época, apresentando os seguintes resultados:

![image5](image5.png)

O modelo conseguiu classificar corretamente uma parcela significativa das imagens. Entretanto, algumas classes apresentaram maior dificuldade de classificação. A classe Residential obteve F1-score de 0,97, enquanto Forest e Industrial alcançaram 0,95. Esses resultados indicam um bom desempenho na identificação dessas categorias. Por outro lado, PermanentCrop apresentou o menor F1-score, com 0,78 e Highway com 0,79. Isso demonstra que o modelo teve maior dificuldade para distinguir essas classes das demais.

**5.1 Análise da matriz de confusão**

A matriz de confusão foi utilizada para identificar os principais erros cometidos pelo modelo, permitindo observar quais classes apresentaram maior confusão durante a classificação. Os três pares de classes com maior quantidade de confusões foram:

![image6](image6.png)

A confusão entre HerbaceousVegetation e PermanentCrop pode estar relacionada à semelhança visual entre determinadas áreas de vegetação. No caso de Highway e River, ambas as classes podem apresentar estruturas alongadas e características visuais semelhantes, dificultando sua diferenciação em determinadas imagens. Já a confusão entre AnnualCrop e PermanentCrop pode estar relacionada à presença de áreas agrícolas com padrões visuais semelhantes. Esses resultados demonstram que, apesar do bom desempenho geral, algumas categorias apresentam características visuais que dificultam sua distinção pela rede neural.

**6\. TREINAMENTO DO SEGUNDO MODELO – COM DATA AUGMENTATION**

Na segunda etapa, foi treinado um novo modelo utilizando a mesma arquitetura e os mesmos hiperparâmetros do primeiro experimento. A principal diferença foi a aplicação de técnicas de aumento de dados exclusivamente nas imagens do conjunto de treinamento. Foram utilizadas as seguintes transformações:

* Espelhamento horizontal aleatório.  
* Espelhamento vertical aleatório.  
* Rotações aleatórias de 0°, 90°, 180° ou 270°.

Tendo como objetivo aumentar a diversidade das imagens utilizadas durante o treinamento, permitindo que a rede neural aprendesse características mais generalizadas e reduzisse sua dependência da orientação original dos objetos. Essas transformações são adequadas para imagens de satélite, pois a orientação espacial das áreas representadas nem sempre é determinante para a identificação da classe. Uma região agrícola, por exemplo, continua pertencendo à mesma categoria independentemente de sua orientação na imagem. As transformações foram aplicadas somente ao conjunto de treinamento. Os conjuntos de validação e teste permaneceram sem alterações, garantindo que a avaliação dos modelos fosse realizada sobre imagens não modificadas artificialmente. Durante o treinamento, o modelo apresentou uma evolução progressiva. Na vigésima época, foi obtida a menor perda de validação, com valor aproximado de 0,1766.

![image7](image7.png)

O treinamento continuou até a vigésima quinta época, quando o mecanismo de Early Stopping foi ativado. Assim como no primeiro modelo, foram utilizados os pesos correspondentes à menor perda de validação. Os resultados obtidos foram:

![image8](image8.png)

Em comparação ao primeiro modelo, foi observado um aumento significativo no desempenho geral da classificação. As classes Residential e SeaLake apresentaram F1-score de 0,98 e 0,97, respectivamente. Forest também obteve um resultado elevado, com 0,97. A classe PermanentCrop continuou apresentando maior dificuldade, com F1-score de 0,90, embora tenha demonstrado uma melhora considerável em relação ao primeiro modelo.

**6.1 Análise da matriz de confusão**

Após a avaliação do segundo modelo, foram identificados os seguintes pares com maior quantidade de confusões:

![image9](image9.png)

Os mesmos três pares continuaram apresentando maior dificuldade de classificação. Entretanto, a quantidade de erros diminuiu consideravelmente. A confusão entre HerbaceousVegetation e PermanentCrop passou de 66 para 35 erros. Já o par Highway e River apresentou uma redução de 56 para 27 erros. Por fim, a confusão entre AnnualCrop e PermanentCrop diminuiu de 38 para 17 erros. Logo, a aplicação do Data Augmentation contribuiu para melhorar a capacidade de generalização do modelo, reduzindo os erros de classificação mesmo entre categorias com características visuais semelhantes.

**7\. COMPARAÇÃO ENTRE OS MODELOS**

Após o treinamento e a avaliação dos dois modelos, foi realizada uma comparação considerando a melhor época, a perda de validação, a acurácia no teste, a precisão macro, o recall macro e o F1-score macro. Os resultados estão apresentados na tabela abaixo:

![image10](image10.png)

Observa-se que o modelo com Data Augmentation apresentou desempenho superior em todas as métricas avaliadas. A acurácia global aumentou de 88,54% para 94,12%, representando uma melhoria de 5,58 pontos percentuais. O F1-score macro também apresentou uma evolução significativa, passando de 88,08% para 93,93%. Outro resultado importante foi a redução da perda de validação, que passou de 0,3513 para 0,1766. Isso demonstra que o segundo modelo apresentou melhor desempenho durante a validação. Em relação à diferença entre as acurácias de treinamento e validação na melhor época de cada modelo, foram obtidos os seguintes valores:

![image11](image11.png)

Como o primeiro modelo tenha apresentado uma diferença menor entre as acurácias na melhor época, isso não significa que ele tenha melhor capacidade de generalização. É importante considerar também o desempenho no conjunto de teste e a evolução das curvas durante o treinamento. No primeiro modelo, a acurácia de treinamento continuou aumentando, enquanto a acurácia de validação apresentou oscilações e deixou de acompanhar esse crescimento. Esse comportamento é um possível indicativo de sobreajuste (*overfitting*). Já no segundo modelo, a aplicação das transformações aumentou a diversidade dos dados de treinamento e contribuiu para melhorar o desempenho no conjunto de validação e no conjunto de teste. A redução da quantidade de erros nos principais pares de classes também reforça a contribuição do aumento de dados para o desempenho do modelo.

**8\. CONCLUSÃO**

Este trabalho aplicou uma Rede Neural Convolucional para classificar imagens de satélite do conjunto EuroSAT RGB, comparando o desempenho do modelo com e sem técnicas de aumento de dados. O modelo inicial, treinado sem modificações nas imagens, atingiu 88,54% de acurácia, mas apresentou dificuldades devido às semelhanças visuais entre algumas classes. Ao introduzir técnicas de Data Augmentation — como espelhamentos e rotações aleatórias — no segundo modelo, a acurácia subiu para 94,12%, acompanhada de melhorias nas métricas de precisão, recall e F1-score macro. Conclui-se que a maior diversidade de imagens durante o treinamento reduziu expressivamente os erros entre categorias semelhantes e proporcionou uma capacidade de classificação mais consistente em novos dados.
