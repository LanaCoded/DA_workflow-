import os
import shutil
import subprocess

deleted_files = [
    "advanced_visualizations.png",
    "analysis_report.html",
    "analysis_report.txt",
    "analysis_visualizations.png",
    "bot2.py",
    "bot_1.py",
    "bot_1_refactored.py",
    "breast_cancer_data.csv",
    "breast_cancer_simple.py",
    "correlation_heatmap.html",
    "data_visualization.png",
    "distribution_comparison.html",
    "gymshark_products.csv",
    "intelligent_analysis_report.txt",
    "intelligent_analyzer.py",
    "interactive_dashboard.html",
    "run_breast_cancer_analysis.py",
    "universal_analyzer.py"
]

os.makedirs("restored_assets", exist_ok=True)

success_count = 0
for file in deleted_files:
    # Git checkout from index (which hasn't been committed yet)
    print(f"Restoring {file}...")
    try:
        subprocess.run(["git", "checkout-index", "-f", "--", file], check=True)
        # Move it to restored_assets
        if os.path.exists(file):
            shutil.move(file, os.path.join("restored_assets", file))
            # Remove from git index to keep it untracked in new location
            subprocess.run(["git", "rm", "--cached", file], check=False)
            success_count += 1
    except Exception as e:
        print(f"Failed to restore {file}: {e}")

print(f"Restored {success_count} files successfully.")
