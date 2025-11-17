import subprocess
import sys

def install_packages():
    packages = [
        'numpy==1.21.6',
        'pandas==1.3.5', 
        'scikit-learn==1.0.2',
        'tensorflow==2.8.0',
        'matplotlib==3.5.3',
        'seaborn==0.11.2',
        'jupyter==1.0.0'
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
    
    print("All packages installed successfully!")

if __name__ == "__main__":
    install_packages()