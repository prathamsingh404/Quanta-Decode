@echo off
echo ==========================================================
echo  Running Quanta-Decode Full Test Suite
echo ==========================================================
python -m unittest discover -s tests -v
if %errorlevel% neq 0 (
    echo [ERROR] Test suite failed!
    exit /b %errorlevel%
)
echo [SUCCESS] All unit and integration tests passed!

