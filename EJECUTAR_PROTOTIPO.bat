@echo off
TITLE AnimalLens AI - Sistema de Inferencia y Diagnostico
color 0A
echo ============================================================
echo      INICIANDO ANIMALLENS AI - PORTAL DE INVESTIGACION
echo ============================================================
echo.
echo Cargando entorno y dependencias del sistema...
echo Por favor espere un momento mientras se abre el navegador...
echo.

:: Detectar ejecutable de Python local o del sistema
if exist ".\env\Scripts\python.exe" (
    set PYTHON_CMD=.\env\Scripts\python.exe
) else (
    set PYTHON_CMD=python
)

:: Lanzar Streamlit en el navegador predeterminado
%PYTHON_CMD% -m streamlit run app_no_supervisado.py --server.headless=false

pause