@echo off
REM Portable Windows Command Prompt wrapper for fuzzy-cli.
REM Works with either standalone fuzzy-engine.exe or source python fuzzy_cli.py.
setlocal EnableDelayedExpansion

if "%~1"=="" (
    echo Usage: fuzzy ^<natural language request^>
    exit /b 1
)

set "SCRIPT_DIR=%~dp0"
set "TMP_OUT=%TEMP%\fuzzy_out_%RANDOM%_%RANDOM%.tmp"
set "TMP_ERR=%TEMP%\fuzzy_err_%RANDOM%_%RANDOM%.tmp"

if exist "%SCRIPT_DIR%fuzzy-engine.exe" (
    "%SCRIPT_DIR%fuzzy-engine.exe" %* >"%TMP_OUT%" 2>"%TMP_ERR%"
) else (
    where fuzzy-engine.exe >nul 2>&1
    if !ERRORLEVEL!==0 (
        fuzzy-engine.exe %* >"%TMP_OUT%" 2>"%TMP_ERR%"
    ) else if exist "%SCRIPT_DIR%fuzzy_cli.py" (
        python "%SCRIPT_DIR%fuzzy_cli.py" %* >"%TMP_OUT%" 2>"%TMP_ERR%"
    ) else (
        echo Error: fuzzy-engine.exe or fuzzy_cli.py not found. 1>&2
        del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
        exit /b 1
    )
)

set "RC=%ERRORLEVEL%"
set "FIRST_LINE="
set /p FIRST_LINE=<"%TMP_OUT%"

if exist "%TMP_ERR%" type "%TMP_ERR%" 1>&2

if "%RC%"=="0" if "!FIRST_LINE:~0,3!"=="CD:" (
    set "TARGET=!FIRST_LINE:~3!"
    del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
    endlocal & cd /d "%TARGET%" & cd
    exit /b 0
)

if "%RC%"=="0" if "!FIRST_LINE:~0,5!"=="OPEN:" (
    set "PAYLOAD=!FIRST_LINE:~5!"
    for /f "tokens=1,* delims=|" %%A in ("!PAYLOAD!") do (
        set "ED=%%A"
        set "TARGET=%%B"
    )
    set "CONFIRM="
    set /p CONFIRM="Proceed? [y/N]: "
    if /i "!CONFIRM!"=="y" (
        start "" "!ED!" "!TARGET!"
    ) else if /i "!CONFIRM!"=="yes" (
        start "" "!ED!" "!TARGET!"
    ) else (
        echo Cancelled. 1>&2
    )
    del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
    exit /b 0
)

if exist "%TMP_OUT%" type "%TMP_OUT%"
del "%TMP_OUT%" "%TMP_ERR%" >nul 2>&1
exit /b %RC%
