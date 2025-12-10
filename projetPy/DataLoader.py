import pandas as pd
import os

class DataLoader:
    # classe pour charger le dataset du projet
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = self._load_data()
    
    def _load_data(self):
        # fonction qui charge le csv
        try:
            df = pd.read_csv(self.file_path)
            print(f"Fichier chargé: {self.file_path}")
            return df
        except FileNotFoundError:
            print(f"Erreur: fichier pas trouvé {self.file_path}")
            return None
        except Exception as e:
            print(f"Problème lors du chargement: {e}")
            return None
    
    def display_info(self):
        # affiche les infos basiques du dataset
        if self.data is not None:
            rows, cols = self.data.shape
            print("-" * 30)
            print(f"Lignes: {rows}")
            print(f"Colonnes: {cols}")
            print("-" * 30)
        else:
            print("Pas de données chargées")
    
    def split_features_target(self, target_column='Diabetes_Status'):
        # sépare X et y pour l'entrainement
        if self.data is None:
            return None, None
        
        if target_column not in self.data.columns:
            print(f"Erreur: colonne {target_column} introuvable")
            return None, None
        
        # X = toutes les features sauf la target
        X = self.data.drop(columns=[target_column])
        
        # y = juste la colonne target (diabete oui/non)
        y = self.data[target_column]
        
        print("Séparation X/y OK")
        return X, y