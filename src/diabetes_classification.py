import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           roc_auc_score, confusion_matrix, roc_curve, brier_score_loss)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
import os
import joblib
import shutil

warnings.filterwarnings('ignore')

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = ['data', 'outputs/results', 'outputs/plots']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ Directories created successfully")

def move_existing_files():
    """Move existing CSV files to results folder"""
    files_to_move = {
        'detailed_fold_results.csv': 'outputs/results/detailed_fold_results.csv',
        'report_ready_results.csv': 'outputs/results/report_ready_results.csv', 
        'summary_results.csv': 'outputs/results/summary_results.csv'
    }
    
    moved_files = []
    for old_path, new_path in files_to_move.items():
        if os.path.exists(old_path):
            shutil.move(old_path, new_path)
            moved_files.append(old_path)
    
    if moved_files:
        print(f"✓ Moved existing files to results: {', '.join(moved_files)}")
    else:
        print("✓ No existing files to move")

def load_data():
    """Load and return diabetes dataset"""
    try:
        df = pd.read_csv('data/diabetes.csv')
        print(f"✓ Dataset loaded: {df.shape}")
        return df
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return None

def preprocess_data(df):
    """Preprocess the diabetes dataset"""
    print("Preprocessing Data...")
    
    # Replace zeros with NaN for specific columns
    columns_to_clean = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in columns_to_clean:
        df[col] = df[col].replace(0, np.nan)
    
    print("Missing values after zero replacement:")
    print(df.isnull().sum())
    
    # Fill missing values with median
    for col in columns_to_clean:
        df[col].fillna(df[col].median(), inplace=True)
    
    print("\nMissing values after imputation:")
    print(df.isnull().sum())
    
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    print(f"\nFinal dataset shape - Features: {X.shape}, Target: {y.shape}")
    return X, y

class DiabetesClassifier:
    def __init__(self):
        self.results = []
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42),
            'LSTM': self.build_lstm_model()
        }

    def build_lstm_model(self):
        """Build LSTM model for classification"""
        model = Sequential([
            LSTM(64, return_sequences=True, dropout=0.3, input_shape=(1, 8)),
            LSTM(32, dropout=0.3),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        return model

    def calculate_additional_metrics(self, y_true, y_pred, y_prob):
        """Calculate all required evaluation metrics"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)

        # Additional metrics
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        balanced_accuracy = (recall + specificity) / 2
        tss = recall - fpr  # True Skill Statistic

        # Heidke Skill Score (HSS)
        n = len(y_true)
        ar = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n
        hss = (tp + tn - ar) / (n - ar) if (n - ar) > 0 else 0

        # AUC
        auc = roc_auc_score(y_true, y_prob)

        # Brier Score and Brier Skill Score
        bs = brier_score_loss(y_true, y_prob)
        bs_climo = np.mean((np.mean(y_true) - y_true) ** 2)
        bss = 1 - (bs / bs_climo) if bs_climo > 0 else 0

        return {
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'P': tp + fn, 'N': tn + fp,
            'Accuracy': accuracy,
            'Balanced_Accuracy': balanced_accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'TPR': recall,
            'TNR': specificity,
            'FPR': fpr,
            'FNR': fnr,
            'Specificity': specificity,
            'TSS': tss,
            'HSS': hss,
            'AUC': auc,
            'BS': bs,
            'BSS': bss,
            'Error_Rate': 1 - accuracy
        }

    def evaluate_models(self, X, y, n_splits=10):
        """Evaluate all models using stratified k-fold cross-validation"""
        print("Starting 10-Fold Cross-Validation...")
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        all_results = {alg: [] for alg in self.models.keys()}

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            print(f"\n-- Fold {fold} --")
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            for alg_name, model in self.models.items():
                print(f"Training {alg_name}...")

                if alg_name == 'LSTM':
                    # Reshape for LSTM: (samples, time_steps, features)
                    X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], 1, X_train_scaled.shape[1])
                    X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], 1, X_test_scaled.shape[1])

                    # Train LSTM
                    model.fit(X_train_reshaped, y_train, epochs=50, batch_size=32, verbose=0)
                    y_prob = model.predict(X_test_reshaped).flatten()
                    y_pred = (y_prob > 0.5).astype(int)

                else:
                    # Traditional ML models
                    model.fit(X_train_scaled, y_train)
                    y_prob = model.predict_proba(X_test_scaled)[:, 1]
                    y_pred = model.predict(X_test_scaled)

                metrics = self.calculate_additional_metrics(y_test, y_pred, y_prob)
                result_row = {'Fold': fold, 'Algorithm': alg_name}
                result_row.update(metrics)
                all_results[alg_name].append(result_row)
                self.results.append(result_row)

                print(f"{alg_name} - Accuracy: {metrics['Accuracy']:.3f}, AUC: {metrics['AUC']:.3f}")

        return all_results

def generate_plots(df, results_df, classifier):
    """Generate and save multiple visualization plots"""
    print("\n📊 Generating plots...")
    
    # Set style for all plots
    plt.style.use('default')
    sns.set_palette("viridis")
    
    # Plot 1: Outcome distribution
    plt.figure(figsize=(10, 6))
    outcome_counts = df['Outcome'].value_counts()
    plt.bar(['No Diabetes (0)', 'Diabetes (1)'], outcome_counts.values, color=['skyblue', 'salmon'])
    plt.title('Diabetes Outcome Distribution')
    plt.xlabel('Outcome')
    plt.ylabel('Count')
    plt.grid(axis='y', alpha=0.3)
    
    for i, count in enumerate(outcome_counts.values):
        plt.text(i, count + 5, str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('outputs/plots/outcome_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Outcome distribution plot saved")
    
    # Plot 2: Correlation heatmap
    plt.figure(figsize=(12, 10))
    correlation_matrix = df.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title('Diabetes Dataset - Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig('outputs/plots/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Correlation heatmap saved")

    # Plot 3: ROC Curves
    plt.figure(figsize=(10, 8))
    X_scaled = StandardScaler().fit_transform(df.drop('Outcome', axis=1))
    y = df['Outcome']

    for alg_name, model in classifier.models.items():
        if alg_name == 'LSTM':
            X_reshaped = X_scaled.reshape(X_scaled.shape[0], 1, X_scaled.shape[1])
            y_prob = model.predict(X_reshaped).flatten()
        else:
            y_prob = model.predict_proba(X_scaled)[:, 1]

        fpr, tpr, _ = roc_curve(y, y_prob)
        auc = roc_auc_score(y, y_prob)
        plt.plot(fpr, tpr, label=f'{alg_name} (AUC = {auc:.3f})', linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - All Algorithms')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('outputs/plots/roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ ROC curves plot saved")

    # Plot 4: Performance Comparison
    summary_data = []
    for alg in ['Random Forest', 'SVM', 'LSTM']:
        alg_results = results_df[results_df['Algorithm'] == alg]
        summary_row = {'Algorithm': alg}
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'TSS', 'HSS']:
            summary_row[metric] = alg_results[metric].mean()
        summary_data.append(summary_row)

    summary_df = pd.DataFrame(summary_data)
    
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for i, metric in enumerate(metrics_to_plot):
        summary_df.plot(x='Algorithm', y=metric, kind='bar', ax=axes[i],
                       color=['skyblue', 'lightgreen', 'salmon'])
        axes[i].set_title(f'{metric} Comparison')
        axes[i].set_ylabel(metric)
        axes[i].tick_params(axis='x', rotation=45)

    # Hide empty subplot
    axes[5].set_visible(False)
    plt.tight_layout()
    plt.savefig('outputs/plots/performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Performance comparison plot saved")

def save_detailed_results(results_df, classifier, X, y):
    """Save detailed results in the required format"""
    print("\n💾 Saving detailed results...")
    
    # Convert to DataFrame
    results_df = pd.DataFrame(classifier.results)
    
    # Save per-fold results
    detailed_results = []
    for alg in ['Random Forest', 'SVM', 'LSTM']:
        alg_results = results_df[results_df['Algorithm'] == alg][['Fold', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC']]
        detailed_results.append(alg_results)
    
    # Save detailed fold results
    results_df.to_csv('outputs/results/detailed_fold_results.csv', index=False)
    
    # Create report-ready results table
    report_columns = ['Fold', 'Algorithm', 'TP', 'TN', 'FP', 'FN', 'Accuracy', 'Precision', 
                     'Recall', 'F1', 'TSS', 'HSS', 'AUC']
    report_df = results_df[report_columns]
    report_df.to_csv('outputs/results/report_ready_results.csv', index=False)
    
    # Create summary results
    summary_data = []
    for alg in ['Random Forest', 'SVM', 'LSTM']:
        alg_results = results_df[results_df['Algorithm'] == alg]
        summary_row = {'Algorithm': alg}
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'TSS', 'HSS', 'BS', 'BSS']:
            summary_row[metric] = alg_results[metric].mean()
        summary_data.append(summary_row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('outputs/results/summary_results.csv', index=False)
    
    # Save models
    joblib.dump(classifier.models['Random Forest'], 'outputs/results/random_forest_model.pkl')
    joblib.dump(classifier.models['SVM'], 'outputs/results/svm_model.pkl')
    classifier.models['LSTM'].save('outputs/results/lstm_model.h5')
    
    print("✓ All detailed results saved successfully")

def print_summary_statistics(results_df):
    """Print summary statistics to terminal"""
    print("\n" + "=" * 80)
    print("SUMMARY RESULTS (Averages across 10 folds)")
    print("=" * 80)
    
    summary_data = []
    for alg in ['Random Forest', 'SVM', 'LSTM']:
        alg_results = results_df[results_df['Algorithm'] == alg]
        summary_row = {'Algorithm': alg}
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC', 'TSS', 'HSS']:
            summary_row[metric] = alg_results[metric].mean()
        summary_data.append(summary_row)
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.round(4))
    
    # Best performing algorithm
    best_accuracy = summary_df.loc[summary_df['Accuracy'].idxmax()]
    best_auc = summary_df.loc[summary_df['AUC'].idxmax()]
    
    print(f"\n🏆 Best Algorithm by Accuracy: {best_accuracy['Algorithm']} ({best_accuracy['Accuracy']:.4f})")
    print(f"🏆 Best Algorithm by AUC: {best_auc['Algorithm']} ({best_auc['AUC']:.4f})")

def main():
    """Main function to run the complete diabetes analysis"""
    print("=" * 60)
    print("        DIABETES CLASSIFICATION ANALYSIS")
    print("        (3 Algorithms + 10-Fold CV)")
    print("=" * 60)
    
    # Step 1: Create directories and move existing files
    create_directories()
    move_existing_files()
    
    # Step 2: Load and preprocess data
    df = load_data()
    if df is None:
        print("❌ Cannot proceed without data. Please check the file location.")
        return
    
    X, y = preprocess_data(df)
    
    # Display basic dataset info in terminal
    print(f"\n📋 Dataset Information:")
    print(f"Shape: {df.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"Target variable: Outcome")
    print(f"Class distribution:\n{y.value_counts()}")
    
    # Step 3: Initialize classifier and run 10-fold CV
    classifier = DiabetesClassifier()
    all_results = classifier.evaluate_models(X, y)
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(classifier.results)
    
    # Step 4: Generate plots
    generate_plots(df, results_df, classifier)
    
    # Step 5: Save detailed results
    save_detailed_results(results_df, classifier, X, y)
    
    # Step 6: Print summary statistics
    print_summary_statistics(results_df)
    
    # Final summary
    print("\n" + "=" * 60)
    print("🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("📁 OUTPUT ORGANIZATION:")
    print("\n📊 PLOTS (in outputs/plots/):")
    plots = ['outcome_distribution.png', 'correlation_heatmap.png', 
             'roc_curves.png', 'performance_comparison.png']
    for plot in plots:
        print(f"  • {plot}")
    
    print("\n📋 RESULTS (in outputs/results/):")
    results_files = [
        'detailed_fold_results.csv', 'report_ready_results.csv', 'summary_results.csv',
        'random_forest_model.pkl', 'svm_model.pkl', 'lstm_model.h5'
    ]
    for result_file in results_files:
        print(f"  • {result_file}")
    
    print("\n🤖 ALGORITHMS IMPLEMENTED:")
    print("  • Random Forest (Mandatory)")
    print("  • SVM (Traditional ML)")
    print("  • LSTM (Deep Learning)")
    
    print(f"\n📊 EVALUATION METHOD: 10-Fold Stratified Cross-Validation")
    print("=" * 60)

if __name__ == "__main__":
    main()