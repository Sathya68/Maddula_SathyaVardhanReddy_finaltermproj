import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
import joblib
import shutil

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

def generate_plots(df):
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
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('outputs/plots/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Correlation heatmap saved")
    
    # Plot 3: Feature distributions by outcome
    plt.figure(figsize=(16, 12))
    features = ['Glucose', 'BMI', 'Age', 'Insulin', 'BloodPressure', 'SkinThickness']
    
    for i, feature in enumerate(features, 1):
        plt.subplot(2, 3, i)
        df[df['Outcome'] == 0][feature].hist(alpha=0.7, label='No Diabetes', bins=20, color='skyblue')
        df[df['Outcome'] == 1][feature].hist(alpha=0.7, label='Diabetes', bins=20, color='salmon')
        plt.xlabel(feature)
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(alpha=0.3)
    
    plt.suptitle('Feature Distributions by Diabetes Outcome')
    plt.tight_layout()
    plt.savefig('outputs/plots/feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Feature distributions plot saved")
    
    # Plot 4: Box plots for key features - USING MATPLOTLIB (NO WARNINGS)
    plt.figure(figsize=(14, 10))
    key_features = ['Glucose', 'BMI', 'Age', 'Insulin']
    
    for i, feature in enumerate(key_features, 1):
        plt.subplot(2, 2, i)
        
        # Create box plots using matplotlib directly
        no_diabetes_data = df[df['Outcome'] == 0][feature]
        diabetes_data = df[df['Outcome'] == 1][feature]
        
        box_data = [no_diabetes_data, diabetes_data]
        box_labels = ['No Diabetes', 'Diabetes']
        
        box_plot = plt.boxplot(box_data, labels=box_labels, patch_artist=True)
        
        # Set colors
        colors = ['skyblue', 'salmon']
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
        
        plt.xlabel('Outcome')
        plt.ylabel(feature)
        plt.grid(alpha=0.3)
    
    plt.suptitle('Box Plots of Key Features by Diabetes Outcome')
    plt.tight_layout()
    plt.savefig('outputs/plots/box_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Box plots saved")

def train_model(df):
    """Train machine learning model and generate results"""
    print("\n🤖 Training machine learning model...")
    
    # Prepare data
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✓ Model trained successfully")
    print(f"✓ Test accuracy: {accuracy:.4f}")
    
    return model, scaler, X_test, y_test, y_pred, y_pred_proba, accuracy

def generate_model_plots(model, X_test, y_test, y_pred, y_pred_proba):
    """Generate model evaluation plots"""
    print("\n📈 Generating model evaluation plots...")
    
    # Plot 5: Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('outputs/plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Confusion matrix plot saved")
    
    # Plot 6: Feature Importance
    plt.figure(figsize=(12, 8))
    feature_importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    plt.barh(feature_importance['feature'], feature_importance['importance'], 
             color='lightseagreen')
    plt.title('Feature Importance - Random Forest')
    plt.xlabel('Importance Score')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/plots/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Feature importance plot saved")

def save_results(model, scaler, X_test, y_test, y_pred, y_pred_proba, accuracy):
    """Save model results and outputs"""
    print("\n💾 Saving results and outputs...")
    
    # Save classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    
    with open('outputs/results/classification_report.txt', 'w') as f:
        f.write("DIABETES CLASSIFICATION RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Model: Random Forest Classifier\n")
        f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
        f.write("Detailed Classification Report:\n")
        f.write(classification_report(y_test, y_pred))
        f.write(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'Actual': y_test.values,
        'Predicted': y_pred,
        'Prediction_Probability': y_pred_proba
    })
    predictions_df.to_csv('outputs/results/predictions.csv', index=False)
    
    # Save model and scaler
    joblib.dump(model, 'outputs/results/diabetes_model.pkl')
    joblib.dump(scaler, 'outputs/results/scaler.pkl')
    
    # Save model performance summary
    performance_summary = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Value': [
            accuracy,
            report['1']['precision'],
            report['1']['recall'],
            report['1']['f1-score']
        ]
    })
    performance_summary.to_csv('outputs/results/performance_summary.csv', index=False)
    
    # Save feature importance
    feature_importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    feature_importance.to_csv('outputs/results/feature_importance.csv', index=False)
    
    print("✓ All results saved successfully")

def main():
    """Main function to run the complete diabetes analysis"""
    print("=" * 60)
    print("        DIABETES CLASSIFICATION ANALYSIS")
    print("=" * 60)
    
    # Step 1: Create directories and move existing files
    create_directories()
    move_existing_files()
    
    # Step 2: Load data
    df = load_data()
    if df is None:
        print("❌ Cannot proceed without data. Please check the file location.")
        return
    
    # Display basic dataset info in terminal
    print(f"\n📋 Dataset Information:")
    print(f"Shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nOutcome distribution:\n{df['Outcome'].value_counts()}")
    
    # Step 3: Generate plots
    generate_plots(df)
    
    # Step 4: Train model
    model, scaler, X_test, y_test, y_pred, y_pred_proba, accuracy = train_model(df)
    if model is None:
        print("❌ Cannot proceed without trained model.")
        return
    
    # Step 5: Generate model plots
    generate_model_plots(model, X_test, y_test, y_pred, y_pred_proba)
    
    # Step 6: Save results
    save_results(model, scaler, X_test, y_test, y_pred, y_pred_proba, accuracy)
    
    # Final summary in terminal
    print("\n" + "=" * 60)
    print("🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("📁 OUTPUT ORGANIZATION:")
    print("\n📊 PLOTS (in outputs/plots/):")
    plots = ['outcome_distribution.png', 'correlation_heatmap.png', 'feature_distributions.png', 
             'box_plots.png', 'confusion_matrix.png', 'feature_importance.png']
    for plot in plots:
        print(f"  • {plot}")
    
    print("\n📋 RESULTS (in outputs/results/):")
    results_files = [
        'classification_report.txt', 'performance_summary.csv', 'predictions.csv',
        'feature_importance.csv', 'diabetes_model.pkl', 'scaler.pkl',
        'detailed_fold_results.csv', 'report_ready_results.csv', 'summary_results.csv'
    ]
    for result_file in results_files:
        print(f"  • {result_file}")
    
    print(f"\n🎯 FINAL MODEL ACCURACY: {accuracy:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()