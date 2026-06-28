import argparse
import sys
import pandas as pd
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from automl_pipeline import AutoMLPipeline
from automl_registry import registry
import subprocess

def print_header(title: str):
    print("="*60)
    print(f"  {title}")
    print("="*60)

def train_command(args):
    print_header("Enterprise AutoML CLI - Train")
    print(f"  [INPUT] Dataset: {args.data}")
    print(f"  [INPUT] Target: {args.target}")
    
    if not Path(args.data).exists():
        print(f"  [ERROR] File not found: {args.data}")
        sys.exit(1)
        
    df = pd.read_csv(args.data)
    print(f"  [INFO] Loaded {len(df)} rows, {len(df.columns)} columns.")
    
    pipeline = AutoMLPipeline(budget=args.budget, hpo_method=args.hpo, hpo_trials=args.trials, open_dashboard=False)
    
    try:
        print("  [START] Orchestrating AutoML pipeline...")
        state = pipeline.run_dataframe(df, target_col=args.target)
        
        print("\n  [SUCCESS] Training Completed.")
        if state.get('metrics'):
            print("  Top Metrics:")
            for k, v in list(state['metrics'].items())[:4]:
                print(f"    {k}: {v:.4f}")
        
        # Save model
        if state.get('model'):
            model_id = registry.register_model(
                model_obj=state['model'],
                model_name=state.get('model_name', 'cli_model'),
                task_type=state.get('task_type', 'unknown'),
                framework='sklearn',
                metrics=state.get('metrics', {}),
                features=state.get('feature_cols', []),
                target=args.target,
                tags=['cli'],
                encoder_obj=state.get('preprocessor')
            )
            registry.set_production_model(model_id)
            print(f"  [REGISTRY] Model saved & set to production: {model_id}")
            
    except Exception as e:
        print(f"  [ERROR] Pipeline failed: {e}")
        sys.exit(1)

def serve_command(args):
    print_header("Enterprise AutoML CLI - Serve")
    print("  [START] Launching FastAPI Production Server on port 8000...")
    try:
        import uvicorn
        # Assuming automl_serving.py has an 'app' instance
        uvicorn.run("automl_serving:app", host="0.0.0.0", port=8000, reload=True)
    except ImportError:
        print("  [ERROR] uvicorn not installed. Run: pip install uvicorn")
        sys.exit(1)
    except Exception as e:
        print(f"  [ERROR] Server failed to start: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Enterprise AutoML Command Line Interface")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train a new AutoML model on a dataset")
    train_parser.add_argument("--data", required=True, help="Path to the CSV dataset")
    train_parser.add_argument("--target", required=True, help="Target column name")
    train_parser.add_argument("--budget", default="fast", choices=["fast", "normal", "exhaustive"], help="Time budget")
    train_parser.add_argument("--trials", type=int, default=5, help="Number of HPO trials")
    train_parser.add_argument("--hpo", default="optuna", choices=["random", "grid", "optuna"], help="HPO method")
    
    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Launch the FastAPI model serving endpoint")
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate the current production model")
    eval_parser.add_argument("--data", required=True, help="Path to evaluation CSV data")
    
    args = parser.parse_args()
    
    if args.command == "train":
        train_command(args)
    elif args.command == "serve":
        serve_command(args)
    elif args.command == "evaluate":
        print("  [WIP] Evaluation command coming soon.")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
