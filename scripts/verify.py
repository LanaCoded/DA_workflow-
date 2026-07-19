"""Final clean verification — all 5 tasks."""
import sys, warnings
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

from automl.orchestration.pipeline import AutoMLPipeline
p = AutoMLPipeline(budget='fast', hpo_method='random', hpo_trials=5, open_dashboard=False)
results = {}

print('[1/5] Binary Classification (Breast Cancer)...')
try:
    r = p.run_binary_demo(include_hpo=False)
    m = r.get('metrics', {})
    lb = r.get('results', {}).get('leaderboard', [])
    print('  OK  accuracy={:.4f}  roc_auc={:.4f}  leaderboard={} models'.format(
        m.get('accuracy',0), m.get('roc_auc',0), len(lb)))
    results['binary'] = 'PASS'
except Exception as e:
    print('  FAIL:', e)
    results['binary'] = 'FAIL'

print('[2/5] Multiclass (Iris)...')
try:
    r = p.run_multiclass_demo()
    m = r.get('metrics', {})
    print('  OK  accuracy={:.4f}'.format(m.get('accuracy', 0)))
    results['multiclass'] = 'PASS'
except Exception as e:
    print('  FAIL:', e)
    results['multiclass'] = 'FAIL'

print('[3/5] Regression (Synthetic)...')
try:
    r = p.run_regression_demo(include_hpo=False)
    m = r.get('metrics', {})
    print('  OK  r2={:.4f}  rmse={:.4f}'.format(m.get('r2', 0), m.get('rmse', 0)))
    results['regression'] = 'PASS'
except Exception as e:
    print('  FAIL:', e)
    results['regression'] = 'FAIL'

print('[4/5] Clustering (Blobs)...')
try:
    r = p.run_clustering_demo()
    m = r.get('metrics', {})
    print('  OK  silhouette={:.4f}  n_clusters={}'.format(
        m.get('silhouette_score', 0), m.get('n_clusters', 0)))
    results['clustering'] = 'PASS'
except Exception as e:
    print('  FAIL:', e)
    results['clustering'] = 'FAIL'

print('[5/5] NLP Text Classification...')
try:
    r = p.run_nlp_demo()
    m = r.get('metrics', {})
    print('  OK  accuracy={:.4f}  f1={:.4f}'.format(m.get('accuracy', 0), m.get('f1', 0)))
    results['nlp'] = 'PASS'
except Exception as e:
    print('  FAIL:', e)
    results['nlp'] = 'FAIL'

print()
print('=== FINAL RESULTS ===')
for k, v in results.items():
    print('  {:<20} {}'.format(k, v))
all_pass = all(v == 'PASS' for v in results.values())
print()
print('ALL TASKS PASSED' if all_pass else 'SOME TASKS FAILED')

# Output file count
from pathlib import Path
files = [f for f in Path('./automl_outputs').rglob('*') if f.is_file()]
print('{} output files generated'.format(len(files)))
