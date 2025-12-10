import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd

class Visualization:
    # classe pour faire les graphiques
    
    def __init__(self, data, target_column='Diabetes_Status'):
        self.data = data
        self.target_column = target_column
        self.output_dir = 'figures'
        
        # crée le dossier figures si il existe pas
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Dossier créé: {self.output_dir}")
    
    def plot_and_save(self, fig, filename):
        # sauvegarde et affiche le graph
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath)
        plt.show()
        plt.close(fig) # libere la memoire
        print(f"Graphique sauvegardé: {filepath}")
    
    def plot_age_distribution(self):
        # graph 1: histogramme des ages
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(self.data['Age'], bins=13, kde=False, color='skyblue', ax=ax)
        ax.set_title('Distribution des Tranches d\'Âge', fontsize=16)
        ax.set_xlabel('Tranche d\'Âge (1 à 13)', fontsize=12)
        ax.set_ylabel('Nombre d\'individus', fontsize=12)
        self.plot_and_save(fig, '01_age_distribution.png')
    
    def plot_bmi_distribution(self):
        # graph 2: histogramme du BMI
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(self.data['BMI'], bins=40, kde=True, color='lightcoral', ax=ax)
        ax.set_title('Distribution de l\'Indice de Masse Corporelle (BMI)', fontsize=16)
        ax.set_xlabel('BMI', fontsize=12)
        ax.set_ylabel('Densité / Fréquence', fontsize=12)
        self.plot_and_save(fig, '02_bmi_distribution.png')
    
    def plot_target_distribution(self):
        # graph 3: barres pour diabetique vs non diabetique
        fig, ax = plt.subplots(figsize=(8, 6))
        labels = ['Non Diabétique (0)', 'Diabétique (1)']
        sns.countplot(x=self.target_column, data=self.data, palette='viridis', ax=ax)
        ax.set_title('Répartition des Individus (Diabétique vs Non Diabétique)', fontsize=16)
        ax.set_xlabel('Statut Diabète', fontsize=12)
        ax.set_xticklabels(labels)
        ax.set_ylabel('Compte', fontsize=12)
        
        total = len(self.data)
        # ajoute les pourcentages sur les barres
        for p in ax.patches:
            height = p.get_height()
            ax.text(p.get_x() + p.get_width()/2., height + 3, 
                   f'{height/total:.1%}', ha="center")
        
        self.plot_and_save(fig, '03_target_distribution.png')
    
    def plot_age_bmi_relation(self):
        # graph 4: boxplot age vs BMI
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.boxplot(x='Age', y='BMI', hue=self.target_column, 
                   data=self.data, palette='coolwarm', ax=ax)
        ax.set_title('Relation entre l\'Âge et l\'IMC, coloré par Statut Diabète', fontsize=16)
        ax.set_xlabel('Tranche d\'Âge (1=18-24, ..., 13=80+)', fontsize=12)
        ax.set_ylabel('BMI', fontsize=12)
        ax.legend(title='Statut Diabète', labels=['Non Diabétique', 'Diabétique'], 
                 loc='upper right')
        self.plot_and_save(fig, '04_age_bmi_relation.png')
    
    def generate_all_plots(self):
        # lance tous les graphiques
        print("\n--- Étape 3: Visualisation des Données ---")
        self.plot_age_distribution()
        self.plot_bmi_distribution()
        self.plot_target_distribution()
        self.plot_age_bmi_relation()
        print("Toutes les visualisations sont complétées et sauvegardées")