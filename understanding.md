Here is all the thing i learnt about AI : 

We are creating a model like this : 

model = Sequential([
    Flatten(input_shape=(28, 28)),    
    Dense(128, activation='relu'),    
    Dense(64, activation='relu'),     
    Dense(10, activation='softmax')   
])

flatten : on transforme juste matrice en tableau de 784 
dense 128 : reseau de 128 neuronnes. CHaque neuronne est une fonction mathématique qui prends le tableau de 784 en entrée, fait le produit scalaire entre son poids et ajoute le biais. ca renvoi un chiffre decimal quoi regul ensuite (x = max(0,x))

    ex : 
        image = [x1, x2, x3] pour une image à 3 pixel
        poids = [p1, p2, p3] pour la liste des poids
        biais = b
        output du neuronne : x = x1p1 + x2p2 + x3p3 + b 
        output regulé = max(x, 0)

on réitère l'operation sur chaque image, avec chaque neuronne, en modifiant à chaque fois le poids en fonction des résultats de l'ia

Pour apprendre, c'est-à-dire pour modifier les poids des focntions de manière à trouver le poids optimal, on pratique la rétropropagation, en remontant chaque couche de neurone et en determinant pour chaque neuronne sa part de responsabilité dans l'erreur, et comment il aurait du ajuster ses poids pour meiux le predire.


