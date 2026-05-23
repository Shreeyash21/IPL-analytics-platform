@echo off
cd /d "%~dp0\.."
set PYTHONPATH=src
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true > streamlit.out.log 2> streamlit.err.log
