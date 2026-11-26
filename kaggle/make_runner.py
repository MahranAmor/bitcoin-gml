"""Packs a notebook into a Kaggle script kernel that executes it and saves the executed .ipynb.
Usage: python kaggle/make_runner.py notebooks/04_gnn_gcn_sage_gat.ipynb"""
import base64, json, sys, os
src = sys.argv[1]; name = os.path.basename(src)
nb = json.load(open(src, encoding='utf-8'))
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
for c in nb['cells']:
    if c['cell_type'] == 'code': c['outputs'], c['execution_count'] = [], None
blob = base64.b64encode(json.dumps(nb, ensure_ascii=False).encode()).decode()
os.makedirs('kaggle/run', exist_ok=True)
open('kaggle/run/runner.py', 'w').write(f'''import base64, subprocess, sys
open("/kaggle/working/{name}", "wb").write(base64.b64decode("{blob}"))
r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=7200", "--ExecutePreprocessor.kernel_name=python3",
                    "/kaggle/working/{name}"])
sys.exit(r.returncode)
''')
json.dump({"id": "adamghorbel/bitcoin-gml-runner", "title": "Bitcoin GML runner", "code_file": "runner.py",
           "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["ellipticco/elliptic-data-set"], "competition_sources": [], "kernel_sources": []},
          open('kaggle/run/kernel-metadata.json', 'w'), indent=1)
print('runner ready for', name)
