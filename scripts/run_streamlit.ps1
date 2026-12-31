# Start TextLab Streamlit workbench (zero-hop in-process engine, bound to localhost)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
