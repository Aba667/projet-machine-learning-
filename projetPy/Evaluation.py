import pandas as pd
import numpy as np 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

class Evaluation:
    # classe pour evaluer les perfs des modeles
    
    def __init__(self, trained_models, X_test, y_test):
        self.trained_models = trained_models 
        self.X_test = X_test
        self.y_test = y_test
        self.results = {}
    
    def evaluate_models(self):
        # test chaque modele sur le jeu de test et calcule les metriques
        print("\n--- Étape 5: Évaluation des Modèles ---")
        
        for name, model in self.trained_models.items():
            print(f"\n- Évaluation de: {name}")
            
            # predictions
            y_pred = model.predict(self.X_test)
            
            # calcul des metriques
            accuracy = accuracy_score(self.y_test, y_pred)
            conf_matrix = confusion_matrix(self.y_test, y_pred)
            
            class_report = classification_report(
                self.y_test, 
                y_pred, 
                target_names=['Non Diabétique (0)', 'Diabétique (1)'], 
                output_dict=True
            )
            
            # stockage des resultats
            self.results[name] = {
                'accuracy': accuracy,
                'confusion_matrix': conf_matrix,
                'classification_report': class_report
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print("  Matrice de confusion:\n", conf_matrix)
        
        return self.results
    
    def display_ranking(self):
        # affiche le classement des modeles par accuracy
        
        # tri par accuracy (du meilleur au pire)
        sorted_results = sorted(
            self.results.items(), 
            key=lambda item: item[1]['accuracy'], 
            reverse=True
        )
        
        ranking_data = []
        for rank, (name, metrics) in enumerate(sorted_results):
            report = metrics['classification_report']
            
            # extraction des metriques importantes
            # j'utilise .get() pour eviter les erreurs si jamais une cle manque
            precision_1 = report.get('Diabétique (1)', {}).get('precision', 0.0)
            recall_1 = report.get('Diabétique (1)', {}).get('recall', 0.0)
            f1_macro = report.get('macro avg', {}).get('f1-score', 0.0)
            
            ranking_data.append({
                'Rang': rank + 1,
                'Modèle': name,
                'Accuracy': metrics['accuracy'],
                'Precision (Diab. 1)': precision_1,
                'Rappel (Diab. 1)': recall_1,
                'F1-Score (Macro)': f1_macro
            })
        
        # creation du dataframe
        ranking_df = pd.DataFrame(ranking_data)
        
        # formatage des colonnes numeriques
        for col in ['Accuracy', 'Precision (Diab. 1)', 'Rappel (Diab. 1)', 'F1-Score (Macro)']:
            ranking_df[col] = ranking_df[col].apply(
                lambda x: f"{float(x):.4f}" if isinstance(x, (int, float)) else f"{x:.4f}"
            )
        
        print("\n--- Classement des Modèles (par Accuracy) ---")
        print(ranking_df.to_markdown(index=False))
        
        return ranking_df