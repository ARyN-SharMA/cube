@echo off
REM Installation script for Rubik's Cube DQN Solver (Windows)

echo ========================================
echo Rubik's Cube DQN Solver - Windows Setup
echo ========================================
echo.

REM Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8+
    pause
    exit /b 1
)

echo [1/2] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/2] Installing package with all dependencies...
echo This will compile the C++ extension (requires Visual Studio Build Tools)
echo.

REM Use pip install . which reads pyproject.toml and handles build deps automatically
pip install .

if errorlevel 1 (
    echo.
    echo ========================================
    echo BUILD FAILED!
    echo ========================================
    echo.
    echo If you see a compiler error, you need Visual Studio Build Tools:
    echo   1. Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
    echo   2. Run the installer
    echo   3. Select "Desktop development with C++"
    echo   4. Install and restart your terminal
    echo   5. Run this script again
    echo.
    pause
    exit /b 1
)

echo.
echo Verifying installation...
python -c "import cube_core; c = cube_core.Cube(); print('cube_core loaded successfully!')"

if errorlevel 1 (
    echo ERROR: cube_core module failed to load
    pause
    exit /b 1
)

echo.
echo ========================================
echo SUCCESS! Installation complete.
echo ========================================
echo.
echo To train the model:
echo   python train.py --quick    (test run, ~5 min)
echo   python train.py --medium   (real training, 2-4 hours)
echo   python train.py --full     (full training, 12-48 hours)
echo.
echo To solve a cube:
echo   python solve.py --scramble 10
echo.
pause
