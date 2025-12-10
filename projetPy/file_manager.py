import os
from datetime import datetime
from sklearn.metrics import classification_report 

class FileManager:
    # classe pour sauvegarder et lire les resultats
    
    def __init__(self, output_file='results.txt'):
        self.output_file = output_file
    
    def save_results(self, results, ranking_df, X_test, y_test, trained_models):
        # enregistre les resultats dans un fichier texte
        print(f"\n--- Étape 6: Sauvegarde des Résultats dans {self.output_file} ---")
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # recupere le meilleur modele (premier du classement)
        if not ranking_df.empty:
            best_model_name = ranking_df.iloc[0]['Modèle']
        else:
            best_model_name = "N/A"
        
        with open(self.output_file, 'w') as f:
            f.write(f"##########################################\n")
            f.write(f"## RÉSULTATS D'ANALYSE ET PRÉDICTION DIABÈTE ##\n")
            f.write(f"##########################################\n")
            f.write(f"Date de l'exécution: {timestamp}\n\n")
            
            # classement des modeles
            f.write("--- CLASSEMENT DES MODÈLES (Par Accuracy) ---\n")
            f.write(ranking_df.to_markdown(index=False))
            f.write("\n\n")
            
            # details du meilleur modele
            f.write(f"--- DÉTAILS DU MEILLEUR MODÈLE: {best_model_name} ---\n")
            if best_model_name in results:
                best_results = results[best_model_name]
                f.write(f"Accuracy: {best_results['accuracy']:.4f}\n")
                f.write("Matrice de Confusion:\n")
                f.write(str(best_results['confusion_matrix']) + "\n")
                f.write("\nRapport de Classification (Détail):\n")
                
                # re-prediction pour avoir le rapport complet
                report_str = classification_report(
                    y_test, 
                    trained_models[best_model_name].predict(X_test), 
                    target_names=['Non Diabétique (0)', 'Diabétique (1)']
                )
                f.write(report_str)
            else:
                f.write("Détails du meilleur modèle non disponibles.\n")
        
        print(f"Résultats sauvegardés avec succès dans {self.output_file}")
    
    def load_results(self):
        # lit et affiche les resultats depuis le fichier
        print(f"\n--- Relire les résultats depuis {self.output_file} ---")
        
        try:
            with open(self.output_file, 'r') as f:
                content = f.read()
            print(content)
            print("Lecture du fichier terminée")
        except FileNotFoundError:
            print(f"Erreur: fichier {self.output_file} introuvable")
        except Exception as e:
            print(f"Erreur lors de la lecture: {e}")