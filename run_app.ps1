$Python = "C:\Users\Lingga\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$App = "C:\Users\Lingga\OneDrive\Documents\New project\app.py"

& $Python -m streamlit run $App --server.headless true --server.port 8502
