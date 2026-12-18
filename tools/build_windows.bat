@echo off
setlocal EnableExtensions
rem ==========================================================================
rem TypeBoard Windows build wrapper
rem ==========================================================================
rem Usage (from anywhere):
rem   tools\build_windows.bat
rem
rem Optional environment overrides:
rem   set PYTHON=py -3.11
rem   set PYTHON=C:\Path\To\python.exe
rem
rem Steps:
rem   1. Check Python and install requirements (numpy + PyInstaller) if needed
rem   2. Train the bundled ANN model if models\model_weights.txt or
rem      models\model_meta.json is missing (prefers tools\train_model.py,
rem      falling back to python -m ai)
rem   3. Validate config, corpus, dictionary, knowledge base, and model
rem   4. Run the offline unittest suite
rem   5. Build release\TypeBoard.exe and release\TypeBoard_Portable\ via
rem      tools\build_windows.py
rem
rem This script never runs Git.
rem ==========================================================================

cd /d "%~dp0\.."

if not exist "main.py" (
    echo [TypeBoard] ERROR: main.py was not found. Run this script from the TypeBoard project folder.
    exit /b 1
)

if defined PYTHON (
    set "PY=%PYTHON%"
) else (
    set "PY=python"
)

echo [TypeBoard] Python command: %PY%
%PY% --version
if errorlevel 1 (
    echo [TypeBoard] ERROR: Python was not found. Install Python 3.11 or 3.12, or set the PYTHON environment variable.
    exit /b 1
)

echo.
echo [TypeBoard] Step 1/5: Checking requirements (tkinter, numpy, PyInstaller)...
%PY% -c "import tkinter" >nul 2>&1
if errorlevel 1 (
    echo [TypeBoard] ERROR: Tkinter is missing from this Python installation. Reinstall Python with tcl/tk enabled.
    goto :error
)
%PY% -c "import numpy, PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo [TypeBoard] Installing requirements from requirements.txt ...
    %PY% -m pip install -r requirements.txt
    if errorlevel 1 goto :error
) else (
    echo [TypeBoard] numpy and PyInstaller are already available.
)

echo.
echo [TypeBoard] Step 2/5: Checking bundled ANN model files...
if not exist "models\model_weights.txt" goto :train_model
if not exist "models\model_meta.json" goto :train_model
echo [TypeBoard] Found models\model_weights.txt and models\model_meta.json.
goto :validate_data

:train_model
echo [TypeBoard] Model files are missing. Training the ANN locally...
if exist "tools\train_model.py" (
    %PY% tools\train_model.py
) else (
    %PY% -m ai
)
if errorlevel 1 goto :error
if not exist "models\model_weights.txt" goto :error
if not exist "models\model_meta.json" goto :error

:validate_data
echo.
echo [TypeBoard] Step 3/5: Validating configuration, data, knowledge base, and model...
%PY% tools\validate_data.py
if errorlevel 1 goto :error

echo.
echo [TypeBoard] Step 4/5: Running the offline unit test suite...
%PY% -m unittest discover -s tests
if errorlevel 1 goto :error

echo.
echo [TypeBoard] Step 5/5: Building Windows executables with PyInstaller...
%PY% tools\build_windows.py --skip-validation --skip-tests
if errorlevel 1 goto :error

echo.
echo [TypeBoard] Build finished successfully.
echo [TypeBoard] One-file executable : release\TypeBoard.exe
echo [TypeBoard] Portable folder     : release\TypeBoard_Portable\
echo [TypeBoard] Portable executable : release\TypeBoard_Portable\TypeBoard.exe
exit /b 0

:error
echo.
echo [TypeBoard] BUILD FAILED. Review the error messages above.
exit /b 1
