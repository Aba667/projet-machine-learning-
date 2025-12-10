from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.base import ClassifierMixin 

class ModelTester:
    # classe pour tester differents algos de classification
    
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.trained_models = {}
        
        # liste des modeles a tester
        # j'ai mis max_iter pour SVM et LogReg parce que sinon ca prend trop de temps
        self.models_to_test = {
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'LogisticRegression': LogisticRegression(max_iter=1000, solver='liblinear', 
                                                     random_state=42),
            'DecisionTree': DecisionTreeClassifier(random_state=42),
            # attention SVM peut etre tres lent sur gros dataset
            'SVM': SVC(random_state=42, gamma='auto', max_iter=1000) 
        }
    
    def train_models(self):
        # entraine tous les modeles sur les donnees d'entrainement
        print("\n--- Étape 4: Entraînement des Modèles ---")
        
        for name, model in self.models_to_test.items():
            print(f"Entraînement du modèle: {name}...", end=" ")
            try:
                # fit le modele
                model.fit(self.X_train, self.y_train)
                self.trained_models[name] = model
                print("Terminé")
            except Exception as e:
                print(f"Erreur avec {name}: {e}")
        
        return self.trained_models