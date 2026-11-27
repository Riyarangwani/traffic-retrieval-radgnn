Set-Location 'c:\Users\hp\Desktop\Project\traffic-retrieval-project-new'
$python = '.\.venv\Scripts\python.exe'

& $python 'scripts\analyze_results.py' --runs 'runs\metr_gru_s42' 'runs\metr_gru_s43' 'runs\metr_gru_s44'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python 'scripts\analyze_results.py' --runs 'runs\metr_no_retrieval_s42' 'runs\metr_no_retrieval_s43' 'runs\metr_no_retrieval_s44'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $python 'scripts\analyze_results.py' --runs 'runs\metr_static_graph_s42' 'runs\metr_static_graph_s43' 'runs\metr_static_graph_s44'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
