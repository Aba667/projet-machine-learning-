import pandas as pd
import os
import shutil 
from datetime import datetime

# imports des classes du projet
from DataLoader import DataLoader
from Preprocessing import Preprocessing
from visualization import Visualization
from ModelTester import ModelTester
from Evaluation import Evaluation
from file_manager import FileManager 

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==============================================================================
# config du projet
# ==============================================================================
PROJECT_FILE_PATH = "diabetes.csv"

# ==============================================================================
# 1. chargement des donnees
# ==============================================================================
print("--- 1. CHARGEMENT DES DONNÉES ---")
data_loader = DataLoader(PROJECT_FILE_PATH)
data_loader.display_info()

X_full, y_full = data_loader.split_features_target(target_column='Diabetes_Status')
print("Données chargées et séparées X/y")

# ==============================================================================
# 2. pretraitement et normalisation
# ==============================================================================
print("\n--- 2. PRÉTRAITEMENT ET NORMALISATION ---")
preprocessor = Preprocessing(X_full, y_full)

# nettoyage
X_clean, y_clean = preprocessor.handle_missing_values()

# separation train/test
X_train, X_test, y_train, y_test = preprocessor.split_data()

# normalisation (important pour logreg et svm)
X_train_scaled, X_test_scaled = preprocessor.normalize_data(X_train, X_test)

# ==============================================================================
# 3. visualisation
# ==============================================================================
data_for_viz = pd.concat([X_clean, y_clean], axis=1) 
visualizer = Visualization(data_for_viz)
visualizer.generate_all_plots() 

# ==============================================================================
# 4. entrainement des modeles
# ==============================================================================
# on utilise les donnees scaled ici
model_tester = ModelTester(X_train_scaled, y_train, X_test_scaled, y_test)
trained_models = model_tester.train_models()

# ==============================================================================
# 5. evaluation
# ==============================================================================
evaluator = Evaluation(trained_models, X_test_scaled, y_test)
results = evaluator.evaluate_models()

# affiche le classement
ranking_df = evaluator.display_ranking() 

# ==============================================================================
# 6. sauvegarde des resultats
# ==============================================================================
file_manager = FileManager()

# sauvegarde
file_manager.save_results(results, ranking_df, X_test_scaled, y_test, trained_models)

# relecture
file_manager.load_results()

print("\n\nC'est bon")