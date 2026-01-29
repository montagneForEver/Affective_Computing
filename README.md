# Mini projet

Objectif : optimisation et évaluation de la performance des modèles pour la reconnaissance des émotions faciales

Etudiant : Marc-Antoine Bernard

Cursus : Master Bihar 2025-26

## Dataset FER-2013

Le dataset Facial Expression Recognition 2013 (FER-2013) a été créé à l'aide de l'API de recherche d'images de Google.

Il contient 35 887 images, avec des émotions telles que "Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise" et "Neutral".

Les images sont aussi classées par usage : 80% train, 10% test, 10% val.

Les données consistent en des images en niveaux de gris de visages de 48x48 pixels. Les visages ont été automatiquement enregistrés de sorte que le visage soit plus ou moins centré et occupe à peu près la même quantité d'espace dans chaque image.

<img src="./img/sample.png">

Les classes sont déséquilibrées.

|emotion|nbre images dataset source|
|-|-|
|Happy   |    8989|
|Neutral |    6198|
|Sad     |    6077|
|Fear    |    5121|
|Angry   |    4953|
|Surprise|    4002|
|Digust  |     547|


Pour la phase d'expérimentation, une sélection aléatoire (avec random_state figé) a été réalisée afin de conserver 547 images par classes (taille de la classe minoritaire) et ainsi obtenir un sous-dataset équilibré. Les images étant déjà classées par usage, la répartition finale par usage est aléatoire mais reste à peu près équilibrée.

<img src="./img/dataset.png">

Les images sont normalisées avant utilisation dans les modèles.

## Baseline
la Baseline est constituée d'un CNN

| Layer (type)                |Output Shape            |  Param # |
|-|-|-|
|**MODULE 1**|  
| conv2d (Conv2D)             |(None, 46, 46, 256)     |  2560    |  
| batch_normalization (BatchNormalization) | (None, 46, 46, 256)    |  1024    |  
| activation (Activation)     |(None, 46, 46, 256)     |  0       |  
| conv2d (Conv2D)           |(None, 46, 46, 256)     |  590080  |  
| batch_normalization (BatchNormalization)| (None, 46, 46, 256)    |  1024    |  
| activation (Activation)   |(None, 46, 46, 256)     |  0       |  
| max_pooling2d (MaxPooling2D)| (None, 23, 23, 256)    |  0       |  
|**MODULE 2**|  
| conv2d (Conv2D)           |(None, 23, 23, 128)     |  295040  |  
| batch_normalization (BatchNormalization)| (None, 23, 23, 128)    |  512     |  
| activation (Activation)   |(None, 23, 23, 128)     |  0       |  
| conv2d (Conv2D)           |(None, 23, 23, 128)     |  147584  |  
| batch_normalization (BatchNormalization)| (None, 23, 23, 128)    |  512     |  
| activation (Activation)   |(None, 23, 23, 128)     |  0       |  
| max_pooling2d (MaxPooling2D)| (None, 11, 11, 128)    |  0       |  
|**MODULE 3**|  
| conv2d (Conv2D)           |(None, 11, 11, 64)      |  73792   |  
| batch_normalization (BatchNormalization)| (None, 11, 11, 64)     |  256     |  
| activation (Activation)   |(None, 11, 11, 64)      |  0       |  
| conv2d (Conv2D)           |(None, 11, 11, 64)      |  36928   |  
| batch_normalization (BatchNormalization)| (None, 11, 11, 64)     |  256     |  
| activation (Activation)   |(None, 11, 11, 64)      |  0       |  
| max_pooling2d (MaxPooling2D)| (None, 5, 5, 64)       |  0       |  
|**MODULE 4**|  
| flatten (Flatten)           |(None, 1600)            |  0       |  
| dense (Dense)               |(None, 512)             |  819712  |  
| batch_normalization (BatchNormalization)| (None, 512)            |  2048    |  
| activation (Activation)   |(None, 512)             |  0       |  
| dense (Dense)             |(None, 256)             |  131328  |  
| batch_normalization (BatchNormalization)| (None, 256)            |  1024    |  
| activation (Activation)   |(None, 256)             |  0       |  
| dense (Dense)             |(None, 128)             |  32896   |  
| batch_normalization (BatchNormalization)| (None, 128)            |  512     |  
| activation (Activation)   |(None, 128)             |  0       |  
|**OUTPUT**|  
| dense (Dense)             |(None, 7)               |  903     |  

Total params: 2,137,991\
Trainable params: 2,134,407\
Non-trainable params: 3,584

La baseline est entrainé avec les paramètres suivants :
- batch de 64 images
- fonction de loss : categorical crossEntropy
- early stop sur la val loss après 4 epoch.
- optimizer Adam :
    - Learning Rate 0.001
    - beta_1=0.9
    - beta_2=0.999
    - epsilon=1e-7
- data augmentation :
    - rotation aléatoire +-10%
    - décalage horizontal aléatoire jusqu'à 10% de la largeur
    - décalage vertical aléatoire jusqu'à 10% de la hauteur
    - zoom aléatoire +-10%
    - retournement horizontal aléatoire (probablement 50%)

le metric d'évaluation est l'accuracy dans la mesure où le dataset est équilibré.

Résultats
<img src="./img/baseline_hist.png">
<img src="./img/baseline_cm.png">

Les expréimentations vont consister à modifier un paramètre et un seul de la baseline et à comparer les output suivant :
- accuracy
- nombre d'epoch
- durée d'epoch

## Expérimentations
### Optimizer RMSProp
Paramétrage RMSprop :
- lr=0.001
- rho=0.9
- momentum=0.0
- epsilon=1e-7

Résultats
<img src="./img/rmsprop_hist.png">
<img src="./img/rmsprop_cm.png">

### Optimizer Adagrad
Paramétrage Adagrad :
- learning_rate=0.001
- initial_accumulator_value=0.1
- epsilon=1e-07

Résultats
<img src="./img/adagrad_hist.png">
<img src="./img/adagrad_cm.png">

### Optimizer SGD
Paramétrage SGD :
- learning_rate=0.01
- momentum=0.0

Résultats
<img src="./img/sgd_hist.png">
<img src="./img/sgd_cm.png">

### Drop Out 20%
Ajout d'un drop out 20% avant la couche finale.

Résultats
<img src="./img/drop_out_20_final_hist.png">
<img src="./img/drop_out_20_final_cm.png">

### Drop Out 40%
idem avec 40%

Résultats
<img src="./img/drop_out_40_final_hist.png">
<img src="./img/drop_out_40_final_cm.png">

### extension de l'architecture

Ajout d'un étage supplémentaire par MODULE

| Layer (type)                |Output Shape           |   Param #   |
|-|-|-|
|**MODULE 1**|  
| conv2d (Conv2D)          |(None, 46, 46, 256)    |   2560      |
| batch_normalization (BatchNormalization)| (None, 46, 46, 256)   |   1024      |
| activation (Activation)  |(None, 46, 46, 256)    |   0         |
| conv2d (Conv2D)          |(None, 46, 46, 256)    |   590080    |
| batch_normalization (BatchNormalization)| (None, 46, 46, 256)   |   1024      |
| activation (Activation)  |(None, 46, 46, 256)    |   0         |
| <mark>conv2d (Conv2D)          |(None, 46, 46, 256)    |   590080    |
| <mark>batch_normalization (BatchNormalization)| (None, 46, 46, 256)   |   1024      |
| <mark>activation (Activation)  |(None, 46, 46, 256)    |   0         |
| max_pooling2d (MaxPooling2D)| (None, 23, 23, 256)   |   0         |
|**MODULE 2**|  
| conv2d (Conv2D)          |(None, 23, 23, 128)    |   295040    |
| batch_normalization (BatchNormalization)| (None, 23, 23, 128)   |   512       |
| activation (Activation)  |(None, 23, 23, 128)    |   0         |
| conv2d (Conv2D)          |(None, 23, 23, 128)    |   147584    |
| batch_normalization (BatchNormalization)| (None, 23, 23, 128)   |   512       |
| activation (Activation)  |(None, 23, 23, 128)    |   0         |
| <mark>conv2d (Conv2D)          |(None, 23, 23, 128)    |   147584    |
| <mark>batch_normalization (BatchNormalization)| (None, 23, 23, 128)   |   512       |
| <mark>activation (Activation)  |(None, 23, 23, 128)    |   0         |
| max_pooling2d (MaxPooling2D)| (None, 11, 11, 128)   |   0         |
|**MODULE 3**|  
| conv2d (Conv2D)          |(None, 11, 11, 64)     |   73792     |
| batch_normalization (BatchNormalization)| (None, 11, 11, 64)    |   256       |
| activation (Activation)  |(None, 11, 11, 64)     |   0         |
| conv2d (Conv2D)          |(None, 11, 11, 64)     |   36928     |
| batch_normalization (BatchNormalization)| (None, 11, 11, 64)    |   256       |
| activation (Activation)  |(None, 11, 11, 64)     |   0         |
| <mark>conv2d (Conv2D)          |(None, 11, 11, 64)     |   36928     |
| <mark>batch_normalization (BatchNormalization)| (None, 11, 11, 64)    |   256       |
| <mark>activation (Activation)  |(None, 11, 11, 64)     |   0         |
| max_pooling2d (MaxPooling2D)| (None, 5, 5, 64)      |   0         |
|**MODULE 4**|  
| flatten (Flatten)         |(None, 1600)           |   0         |
| dense (Dense)            |(None, 512)            |   819712    |
| batch_normalization (BatchNormalization)| (None, 512)           |   2048      |
| activation (Activation)  |(None, 512)            |   0         |
| dense (Dense)            |(None, 256)            |   131328    |
| batch_normalization (BatchNormalization)| (None, 256)           |   1024      |
| activation (Activation)  |(None, 256)            |   0         |
| dense (Dense)            |(None, 128)            |   32896     |
| batch_normalization (BatchNormalization)| (None, 128)           |   512       |
| activation (Activation)  |(None, 128)            |   0         |
| <mark>dense (Dense)            |(None, 64)             |   8256      |
| <mark>batch_normalization (BatchNormalization)| (None, 64)            |   256       |
| <mark>activation (Activation)  |(None, 64)             |   0         |
|**OUTPUT**|  
| dense (Dense)            |(None, 7)              |   455       |

Total params: 2,922,439\
Trainable params: 2,917,831\
Non-trainable params: 4,608

Résultats
<img src="./img/extended_hist.png">
<img src="./img/extended_cm.png">

### VGG16
Fine tuning du modèle VGG16

Résultats
<img src="./img/vgg16_hist.png">
<img src="./img/vgg16_cm.png">

### VGG19
Fine tuning du modèle VGG19

Résultats
<img src="./img/vgg19_hist.png">
<img src="./img/vgg19_cm.png">

### Simple
Utilisation d'un modèle plus simple que la baseline

| Layer (type)                |Output Shape            |  Param # |
|-|-|-|
|**MODULE 1**|  
| conv2d (Conv2D)             |(None, 48, 48, 64)      |  640     |  
| batch_normalization (BatchNormalization)| (None, 48, 48, 64)     |  256     |  
| activation (Activation)     |(None, 48, 48, 64)      |  0       |  
| max_pooling2d (MaxPooling2D)| (None, 24, 24, 64)     |  0       |  
| dropout (Dropout)           |(None, 24, 24, 64)      |  0       |  
|**MODULE 2**|  
| conv2d_1 (Conv2D)           |(None, 24, 24, 128)     |  73856   |  
| batch_normalization_1 (BatchNormalization)| (None, 24, 24, 128)    |  512     |  
| activation_1 (Activation)   |(None, 24, 24, 128)     |  0       |  
| max_pooling2d_1 (MaxPooling2D)| (None, 12, 12, 128)    |  0       |  
| dropout_1 (Dropout)         |(None, 12, 12, 128)     |  0       |  
|**MODULE 3**|  
| conv2d_2 (Conv2D)           |(None, 12, 12, 256)     |  295168  |  
| batch_normalization_2 (BatchNormalization)| (None, 12, 12, 256)    |  1024    |  
| activation_2 (Activation)   |(None, 12, 12, 256)     |  0       |  
| max_pooling2d_2 (MaxPooling2D)| (None, 6, 6, 256)      |  0       |  
| dropout_2 (Dropout)         |(None, 6, 6, 256)       |  0       |  
|**MODULE 4**|  
| conv2d_3 (Conv2D)           |(None, 6, 6, 512)       |  1180160 |  
| batch_normalization_3 (BatchNormalization)| (None, 6, 6, 512)      |  2048    |  
| activation_3 (Activation)   |(None, 6, 6, 512)       |  0       |  
| max_pooling2d_3 (MaxPooling2D)| (None, 3, 3, 512)      |  0       |  
| dropout_3 (Dropout)         |(None, 3, 3, 512)       |  0       |  
|**MODULE 5**|  
| flatten (Flatten)           |(None, 4608)            |  0       |  
| dense (Dense)               |(None, 512)             |  2359808 |  
| batch_normalization_4 (BatchNormalization)| (None, 512)            |  2048    |  
| activation_4 (Activation)   |(None, 512)             |  0       |  
| dropout_4 (Dropout)         |(None, 512)             |  0       |  
| dense_1 (Dense)             |(None, 256)             |  131328  |  
| batch_normalization_5 (BatchNormalization)| (None, 256)            |  1024    |  
| activation_5 (Activation)   |(None, 256)             |  0       |  
| dropout_5 (Dropout)         |(None, 256)             |  0       |  
|**OUTPUT**|  
| dense_2 (Dense)             |(None, 7)               |  1799    |  
| activation_6 (Activation)   |(None, 7)               |  0       |  
                                                                 
Total params: 4,049,671\
Trainable params: 4,046,215\
Non-trainable params: 3,456

Résultats
<img src="./img/simple_hist.png">
<img src="./img/simple_cm.png">

### XCeption
Fine tuning du modèle XCeption dérivé de ResNet v2 :
- activation avant la convolution afin de stabiliser la convolution
- utilisation d'un separableConv2D pour réduire le cout computationnel des features (Depthwise + Pointwise)
- utilisation d'un résiduel pour réduire la gradient vanishing

Résultats
<img src="./img/xception_hist.png">
<img src="./img/xception_cm.png">

### DenseNet
Fine tuning du modèle DenseNet

Résultats
<img src="./img/densenet_hist.png">
<img src="./img/densenet_cm.png">


## Résultats

<img src="./img/accuracy.png">
<img src="./img/nbre_epoch.png">
<img src="./img/duree_epoch.png">
<img src="./img/nbre_classes.png">

L'utilisation de l'optimizer RMSProp obtient le meilleur résultat en terme d'accuracy. Cela explique pourquoi cette configuration va plus loin dans l'entrainement et prédit d'avantage de classes que les autres. Par ailleurs, cet optimizer a les mêmes performance de calcul que les 3 autres (Adam, Adagrad et SGD). Il est interessant de noter que Adagrad et SGD prédisent beaucoup moins de classes que Adam et RMSProp.

Le drop out apporte une légère amélioration d'accuracy en réduisant l'overfitting. La réduction d'overfitting apportée par le drop out 40% en particulier permet de monter le nombre de classes prédites. Pour autant, l'amélioration est faible car le early stop limite l'overfitting.

Les autres expérimentations ont conduits à une dégradation de l'accuracy.

Le modèle baseline avec l'optimizer RMSProp a été entrainé sur l'ensemble du dataset d'origine, sans data augmentation jusqu'à l'epoch 15 puis avec data augmentation, et en ajoutant un poids de classe calculé avec la bibliothèque scikit-learn. Le modèle over-fit rapidement sans data augmentation (en moins de 10 epochs). La data augmentation limite l'over fitting mais n'apporte pas significativement d'amélioration du modèle. Le meilleur entrainement (selon val_auc) obtient une <b>Accuracy de 57.48%</b> et un <b>F1-score de 58.04%</b>. Le F1 score a été calculé par moyenne pondérée (argument `average='weighted'` de scikit-learn). F1-score et Accuracy sont très proches car la matrice de confusion est bien équilibrée, grâce au poids de classe pendant l'entrainement.

<img src="./img/final_model_hist.png">
<img src="./img/final_model_cm.png">
