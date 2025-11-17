import subprocess
import sys

def install_packages():
    packages = [
        'pandas',
        'numpy', 
        'matplotlib',
        'seaborn',
        'scikit-learn',
        'jupyter',
        'joblib'
    ]
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            print(f"✓ Successfully installed {package}")
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {package}")

if __name__ == "__main__":
    install_packages()
    print("\nAll packages installed successfully!")