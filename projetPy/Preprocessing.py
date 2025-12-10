import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class Preprocessing:
    # classe pour preparer les donnees avant l'entrainement
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
    
    def handle_missing_values(self):
        # enleve les lignes avec des NaN
        if self.X is None or self.y is None:
            print("Erreur: données X ou y pas chargées")
            return None, None
        
        initial_rows = self.X.shape[0]
        target_name = self.y.name 
        
        # on combine X et y, on vire les NaN et on reset les index
        combined_df = pd.concat([self.X, self.y], axis=1).dropna().reset_index(drop=True)
        
        # on re-separe apres
        self.y = combined_df[target_name]
        self.X = combined_df.drop(columns=[target_name])
        
        dropped_rows = initial_rows - self.X.shape[0]
        print(f"Valeurs manquantes traitées. {dropped_rows} lignes supprimées")
        return self.X, self.y
    
    def split_data(self, test_size=0.2, random_state=42):
        # separe en train/test (80/20)
        if self.X is None or self.y is None or self.X.empty or self.y.empty:
            print("Erreur: données vides, impossible de séparer")
            return None, None, None, None
        
        print(f"\nSéparation des données (train: {1-test_size} | test: {test_size})...")
        
        # split avec stratify pour garder les proportions
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, 
            self.y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=self.y 
        )
        
        print("Séparation OK")
        print(f"   Train: {X_train.shape[0]} lignes")
        print(f"   Test: {X_test.shape[0]} lignes")
        
        return X_train, X_test, y_train, y_test
    
    def normalize_data(self, X_train, X_test):
        # normalisation avec StandardScaler
        # important pour les modèles comme regression logistique ou SVM
        print("\nNormalisation en cours...")
        
        scaler = StandardScaler()
        # on fit seulement sur le train pour eviter le data leakage
        X_train_scaled = scaler.fit_transform(X_train)
        
        # puis on applique sur le test
        X_test_scaled = scaler.transform(X_test)
        
        # reconversion en DataFrame pour garder les noms de colonnes
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
        
        print("Normalisation terminée")
        return X_train_scaled, X_test_scaled