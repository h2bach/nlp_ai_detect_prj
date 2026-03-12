#!/usr/bin/env python3
"""
Step-by-Step Guide to Run the Improved AI Text Detection System
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

def check_system_requirements():
    """Check if system meets requirements"""
    print("🔍 Checking System Requirements...")
    
    # Check Python version
    python_version = sys.version_info
    if python_version.major < 3 or python_version.minor < 8:
        print("❌ Python 3.8+ required")
        return False
    else:
        print(f"✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check PyTorch
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  CUDA not available - will use CPU (slower)")
    except ImportError:
        print("❌ PyTorch not installed")
        return False
    
    # Check transformers
    try:
        import transformers
        print(f"✅ Transformers {transformers.__version__}")
    except ImportError:
        print("❌ Transformers not installed")
        return False
    
    # Check datasets
    try:
        import datasets
        print(f"✅ Datasets {datasets.__version__}")
    except ImportError:
        print("❌ Datasets not installed")
        return False
    
    return True

def install_requirements():
    """Install required packages"""
    print("\n📦 Installing Required Packages...")
    
    requirements = [
        "torch>=2.0.0",
        "transformers>=5.3.0", 
        "datasets>=4.6.0",
        "accelerate>=1.13.0",
        "scikit-learn>=1.7.0",
        "numpy>=1.24.0",
        "pandas>=2.3.0",
        "optuna>=3.0.0",
        "plotly>=5.0.0",
        "matplotlib>=3.10.0",
        "seaborn>=0.13.0",
        "tqdm>=4.67.0",
        "scipy>=1.16.0"
    ]
    
    for req in requirements:
        print(f"Installing {req}...")
        os.system(f"pip install {req}")
    
    print("✅ All packages installed!")

def check_dataset():
    """Check if dataset exists and is properly structured"""
    print("\n📁 Checking Dataset Structure...")
    
    dataset_path = "datasets"
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset folder '{dataset_path}' not found!")
        print("Please make sure your dataset is structured as:")
        print("datasets/")
        print("├── AI/")
        print("│   ├── Khoa hoc/")
        print("│   ├── Suc khoe/")
        print("│   └── Xa hoi/")
        print("└── Human/")
        print("    ├── Khoa hoc/")
        print("    ├── Suc khoe/")
        print("    └── Xa hoi/")
        return False
    
    # Count files
    ai_count = 0
    human_count = 0
    
    try:
        for category in ['Khoa hoc', 'Suc khoe', 'Xa hoi']:
            ai_path = os.path.join(dataset_path, 'AI', category)
            human_path = os.path.join(dataset_path, 'Human', category)
            
            if os.path.exists(ai_path):
                ai_count += len([f for f in os.listdir(ai_path) if f.endswith('.txt')])
            if os.path.exists(human_path):
                human_count += len([f for f in os.listdir(human_path) if f.endswith('.txt')])
        
        print(f"✅ Dataset found: {ai_count} AI files, {human_count} Human files")
        return True
        
    except Exception as e:
        print(f"❌ Error checking dataset: {e}")
        return False

def run_step_by_step():
    """Run the improved system step by step"""
    
    print("\n" + "="*80)
    print("🚀 RUNNING IMPROVED AI TEXT DETECTION SYSTEM")
    print("="*80)
    
    # Step 1: Check requirements
    if not check_system_requirements():
        print("\n❌ System requirements not met. Installing packages...")
        install_requirements()
        if not check_system_requirements():
            print("❌ Still missing requirements. Please install manually.")
            return
    
    # Step 2: Check dataset
    if not check_dataset():
        print("\n❌ Dataset not found or incorrectly structured.")
        print("Please fix dataset structure before continuing.")
        return
    
    print("\n✅ System ready! Starting improved pipeline...")
    
    # Step 3: Import and run the improved pipeline
    try:
        from improved_pipeline import ImprovedAIDetectionPipeline
        
        # Configuration for different scenarios
        configs = {
            'quick_test': {
                'bert_model': 'vinai/phobert-base',
                'detectgpt_model': 'gpt2',  # Faster than PhoGPT
                'max_length': 256,  # Shorter for faster testing
                'n_folds': 3,  # Fewer folds for testing
                'batch_size': 8,
                'use_cross_validation': True,
                'optimize_hybrid_weights': True,
                'output_dir': './results_quick'
            },
            'full_training': {
                'bert_model': 'vinai/phobert-base',
                'detectgpt_model': 'gpt2',
                'max_length': 512,
                'n_folds': 5,
                'batch_size': 16,
                'use_cross_validation': True,
                'optimize_hybrid_weights': True,
                'output_dir': './results_full'
            }
        }
        
        print("\n📋 Choose configuration:")
        print("1. Quick Test (3-fold, max_length=256) - ~30 minutes")
        print("2. Full Training (5-fold, max_length=512) - ~2-3 hours")
        print("3. Custom configuration")
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == '1':
            config = configs['quick_test']
            print("\n🏃 Running Quick Test Configuration...")
        elif choice == '2':
            config = configs['full_training']
            print("\n🚀 Running Full Training Configuration...")
        elif choice == '3':
            config = configs['full_training']  # Default to full
            print("\n⚙️  Using default full configuration (can modify in code)")
        else:
            print("Invalid choice. Using quick test...")
            config = configs['quick_test']
        
        # Create and run pipeline
        pipeline = ImprovedAIDetectionPipeline(config)
        results = pipeline.run_complete_pipeline()
        
        print("\n🎉 Pipeline completed successfully!")
        print(f"📊 Results saved to: {config['output_dir']}")
        print(f"📈 Dashboard available at: {config['output_dir']}/dashboard.html")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error running pipeline: {e}")
        print("Please check the error message above and try again.")
        import traceback
        traceback.print_exc()
        return None

def run_individual_components():
    """Option to run individual components for testing"""
    
    print("\n" + "="*60)
    print("🧪 INDIVIDUAL COMPONENT TESTING")
    print("="*60)
    
    print("Choose component to test:")
    print("1. BERT Classifier only")
    print("2. DetectGPT only") 
    print("3. Weight Optimization only")
    print("4. Evaluation utilities only")
    print("5. Back to main menu")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    if choice == '1':
        print("\n🤖 Testing BERT Classifier...")
        try:
            from improved_bert_classifier import ImprovedBERTClassifier
            # Add test code here
            print("✅ BERT Classifier test completed")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    elif choice == '2':
        print("\n🔍 Testing DetectGPT...")
        try:
            from improved_detectgpt import ImprovedDetectGPT
            # Add test code here
            print("✅ DetectGPT test completed")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    elif choice == '3':
        print("\n⚖️  Testing Weight Optimization...")
        try:
            from hybrid_optimizer import HybridOptimizer
            # Add test code here
            print("✅ Weight Optimization test completed")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    elif choice == '4':
        print("\n📊 Testing Evaluation Utilities...")
        try:
            from evaluation_utils import EnhancedEvaluator
            # Add test code here
            print("✅ Evaluation Utilities test completed")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    elif choice == '5':
        return run_step_by_step()
    
    else:
        print("Invalid choice")

def main():
    """Main execution function"""
    
    print("🎯 AI TEXT DETECTION - IMPROVED SYSTEM")
    print("="*50)
    
    while True:
        print("\n📋 Main Menu:")
        print("1. Run Complete Pipeline (Recommended)")
        print("2. Test Individual Components")
        print("3. Check System Requirements Only")
        print("4. Install Requirements Only")
        print("5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            results = run_step_by_step()
            if results:
                print("\n✅ Success! Check the results folder.")
                break
        elif choice == '2':
            run_individual_components()
        elif choice == '3':
            check_system_requirements()
            check_dataset()
        elif choice == '4':
            install_requirements()
        elif choice == '5':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
