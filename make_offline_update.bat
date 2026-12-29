@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem ============================================================
rem  PolyglotSTT v1.7 - offline update builder
rem
rem  Run this on the ONLINE machine where PolyglotSTT is
rem  installed and working. It produces, next to this folder:
rem
rem     PolyglotSTT-update-v1.7-offline\      (the package)
rem     PolyglotSTT-update-v1.7-offline.zip   (same, zipped to the
rem                                            Desktop when possible)
rem
rem  The package carries the v1.7 source, a portable Python
rem  3.11 runtime, every dependency wheel and the two Cohere
rem  Transcribe 2 models, so apply_offline_update.bat can upgrade a
rem  v1.6.3 install with no internet. (Older 1.4.16+ installs work
rem  too; the target's existing models_cache\ is left untouched.)
rem
rem  Bundled models (GGUF, transcribe.cpp):
rem    Cohere Transcribe 2        Q8_0   (2.35 GB, default)
rem    Cohere Transcribe 2 Nano   Q8_0   (528 MB, fast)
rem
rem  Missing Cohere weights are downloaded here automatically
rem  (huggingface_hub in venv) before staging.
rem
rem  Usage:  make_offline_update.bat [--no-pause]
rem ============================================================

set "PKG_VER=1.7"
set "PKG_NAME=PolyglotSTT-update-v1.7-offline"
set "OUTDIR=%~dp0..\%PKG_NAME%"
set "ZIP=%~dp0..\%PKG_NAME%.zip"
set "PY=%~dp0venv\Scripts\python.exe"

rem RAR parts are written here. Ask the shell first so a OneDrive-moved
rem Desktop still resolves, then fall back to the usual path.
set "DESKTOP=%USERPROFILE%\Desktop"
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('Desktop')" 2^>nul`) do if not "%%D"=="" set "DESKTOP=%%D"

set "NO_PAUSE="
set "NO_ARCHIVE="
for %%a in (%*) do (
    if /i "%%~a"=="--no-pause" set "NO_PAUSE=1"
    if /i "%%~a"=="--no-archive" set "NO_ARCHIVE=1"
)

echo ============================================================
echo  PolyglotSTT offline update builder  (target v%PKG_VER%)
echo  Source: %~dp0
echo ============================================================
echo.

if not exist "%PY%" goto NO_VENV

rem ---------------------------------------------------------- 0. version
rem Read via a temp file: "for /f in (`"quoted.exe" ...`)" loses the quotes
rem and fails with "not recognized as an internal or external command".
"%PY%" -c "import core.config as c;print(c.APP_VERSION)" > "%~dp0_pkg_ver.tmp" 2>nul
set "APPV="
if exist "%~dp0_pkg_ver.tmp" set /p APPV=<"%~dp0_pkg_ver.tmp"
del /f /q "%~dp0_pkg_ver.tmp" >nul 2>&1
if not defined APPV goto NO_VERSION
echo [0/5] Source version: %APPV%
if not "%APPV%"=="%PKG_VER%" (
    echo.
    echo ERROR: this folder reports version %APPV%, but this builder
    echo        produces the %PKG_VER% package.
    goto FAIL
)

rem ---------------------------------------------------------- 1. wheels
echo.
echo [1/5] Auditing wheels\ against every requirements file...
echo       ^(a group that cannot resolve offline is re-downloaded^)
set "AUDIT_FAIL="
for %%R in (requirements.txt requirements-whisper.txt requirements-canary.txt requirements-qwen.txt requirements-granite2b.txt) do (
    if exist "%%R" call :AUDIT_ONE "%%R"
)
if defined AUDIT_FAIL goto AUDIT_ERR

rem ---------------------------------------------------------- 2. python
echo.
echo [2/5] Portable Python runtime...
call :MAKE_PYTHON
if errorlevel 1 goto PYTHON_ERR

rem ---------------------------------------------------------- 3. models
echo.
echo [3/5] Checking the models that will be bundled...
call :CHECK_MODELS
if errorlevel 1 goto MODEL_ERR

rem ---------------------------------------------------------- 4. stage
echo.
echo [4/5] Staging the package...
call :STAGE
if errorlevel 1 goto STAGE_ERR

rem ---------------------------------------------------------- 5. archive
echo.
if defined NO_ARCHIVE (
    echo [5/5] Archiving skipped ^(--no-archive^).
    echo   Staged folder: %OUTDIR%
    if not defined NO_PAUSE pause
    exit /b 0
)
echo [5/5] Writing the zip ^(and split RAR volumes if WinRAR is installed^)...
call :MAKE_ARCHIVE
if errorlevel 1 goto ZIP_ERR

echo   Staged folder: %OUTDIR%
echo.
echo ============================================================
echo  Package ready:
echo    %ZIP%
if exist "%DESKTOP%\%PKG_NAME%.part1.rar" (
    echo    %DESKTOP%\%PKG_NAME%.part1.rar ...  ^(990 MB volumes^)
)
echo.
echo  Copy the zip ^(or EVERY .partN.rar^) to the offline machine,
echo  extract it so that payload\ sits next to
echo  apply_offline_update.bat, then double-click that bat.
echo ============================================================
if not defined NO_PAUSE pause
exit /b 0

:MAKE_ARCHIVE
rem WinRAR multi-volume, 990 MB per part, written to the Desktop.
rem -ep1 drops the leading path so the archive extracts into one folder.
set "RAR_EXE=%ProgramFiles%\WinRAR\Rar.exe"
if not exist "%RAR_EXE%" set "RAR_EXE=%ProgramFiles(x86)%\WinRAR\Rar.exe"
if not exist "%RAR_EXE%" goto MAKE_ZIP
if not exist "%DESKTOP%" mkdir "%DESKTOP%" >nul 2>&1
del /f /q "%DESKTOP%\%PKG_NAME%.part*.rar" >nul 2>&1
pushd "%OUTDIR%"
"%RAR_EXE%" a -r -ep1 -m1 -v990m -y "%DESKTOP%\%PKG_NAME%.rar" payload apply_offline_update.bat readme.txt > "%OUTDIR%\..\_rar.log" 2>&1
set "RAR_RC=%errorlevel%"
popd
if not "%RAR_RC%"=="0" goto MAKE_ARCHIVE_FAIL
if not exist "%DESKTOP%\%PKG_NAME%.part1.rar" goto MAKE_ZIP
dir /b "%DESKTOP%\%PKG_NAME%.part*.rar" > "%OUTDIR%\..\_rar_parts.tmp" 2>nul
for /f "usebackq tokens=*" %%P in ("%OUTDIR%\..\_rar_parts.tmp") do echo   Part:  %%P
if exist "%OUTDIR%\..\_rar_parts.tmp" del /f /q "%OUTDIR%\..\_rar_parts.tmp" >nul 2>&1
rem Also leave a single zip: it is easier for people without WinRAR.
goto MAKE_ZIP

:MAKE_ARCHIVE_FAIL
echo   RAR failed - see _rar.log next to this folder.
goto MAKE_ZIP

:MAKE_ZIP
echo   Writing a single zip ^(one top-level folder inside^)...
if exist "%ZIP%" del /f /q "%ZIP%"
where tar >nul 2>&1
if errorlevel 1 goto NO_TAR
pushd "%~dp0.."
tar -a -c -f "%ZIP%" "%PKG_NAME%" >nul 2>&1
set "ZIP_RC=%errorlevel%"
popd
if not "%ZIP_RC%"=="0" exit /b 1
if not exist "%ZIP%" exit /b 1
for %%A in ("%ZIP%") do echo   Zip:   %%~nxA  ^(%%~zA bytes^)
exit /b 0


rem ============================================================ helpers
:AUDIT_ONE
rem %1 = requirements file. Recreates missing wheels, then re-checks.
set "REQFILE=%~1"
set "TMPREQ=%~dp0_pkg_req.tmp"
findstr /v /r /b /c:"-" /c:"#" "%REQFILE%" > "%TMPREQ%" 2>nul
if not exist "%TMPREQ%" goto :EOF
if not exist "%~dp0wheels" mkdir "%~dp0wheels" >nul 2>&1

"%PY%" -m pip install --dry-run --ignore-installed --no-index --find-links="%~dp0wheels" -r "%TMPREQ%" >nul 2>&1
if not errorlevel 1 (
    echo       OK      %REQFILE%
    del /f /q "%TMPREQ%" >nul 2>&1
    exit /b 0
)

echo       MISSING %REQFILE% - re-downloading wheels...
"%PY%" -m pip download --only-binary=:all: -r "%TMPREQ%" -d "%~dp0wheels" --extra-index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :AUDIT_ONE_FAIL

"%PY%" -m pip install --dry-run --ignore-installed --no-index --find-links="%~dp0wheels" -r "%TMPREQ%" >nul 2>&1
if errorlevel 1 goto :AUDIT_ONE_FAIL
echo       FIXED   %REQFILE%
del /f /q "%TMPREQ%" >nul 2>&1
exit /b 0

:AUDIT_ONE_FAIL
del /f /q "%TMPREQ%" >nul 2>&1
echo       FAILED  %REQFILE% - cannot be satisfied offline.
set "AUDIT_FAIL=1"
exit /b 1

:MAKE_PYTHON
if exist "%~dp0python\python.exe" (
    "%~dp0python\python.exe" -c "import sys,venv,ensurepip,tkinter;sys.exit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>&1
    if not errorlevel 1 (
        echo       Reusing existing python\ runtime.
        exit /b 0
    )
    echo       Existing python\ is unusable - rebuilding it.
    rmdir /s /q "%~dp0python" >nul 2>&1
)
echo       Copying the base Python 3.11 runtime (stdlib + tkinter)...
"%PY%" -c "import sys;print(sys.base_prefix)" > "%~dp0_pkg_base.tmp" 2>nul
set "BASEPY="
if exist "%~dp0_pkg_base.tmp" set /p BASEPY=<"%~dp0_pkg_base.tmp"
del /f /q "%~dp0_pkg_base.tmp" >nul 2>&1
if not exist "%BASEPY%\python.exe" goto MAKE_PYTHON_FAIL
robocopy "%BASEPY%" "%~dp0python" /E /NFL /NDL /NJH /NJS /XD "%BASEPY%\Lib\site-packages" "%BASEPY%\Doc" "%BASEPY%\Tools" "%BASEPY%\include" "%BASEPY%\libs" >nul 2>&1
if errorlevel 8 goto MAKE_PYTHON_FAIL
"%~dp0python\python.exe" -c "import sys,venv,ensurepip,tkinter" >nul 2>&1
if errorlevel 1 goto MAKE_PYTHON_FAIL
echo       Portable Python ready.
exit /b 0

:MAKE_PYTHON_FAIL
echo       ERROR: could not build the portable python\ runtime.
exit /b 1

:CHECK_MODELS
call :ENSURE_COHERE_MODEL "cohere-transcribe-2.0-q8_0" "cohere-transcribe-2.0-Q8_0.gguf" 2000000000 "Cohere Transcribe 2 Q8_0"
call :ENSURE_COHERE_MODEL "cohere-transcribe-2.0-nano-q8_0" "cohere-transcribe-2.0-nano-Q8_0.gguf" 500000000 "Cohere Transcribe 2 Nano Q8_0"
call :NEED_FILE "models_cache\cohere-transcribe-2\cohere-transcribe-2.0-Q8_0.gguf" 2000000000 "Cohere Transcribe 2 Q8_0"
if errorlevel 1 exit /b 1
call :NEED_FILE "models_cache\cohere-transcribe-2\cohere-transcribe-2.0-nano-Q8_0.gguf" 500000000 "Cohere Transcribe 2 Nano Q8_0"
if errorlevel 1 exit /b 1
exit /b 0

:ENSURE_COHERE_MODEL
rem %1 model id, %2 filename, %3 min bytes, %4 label
if not exist "%~dp0models_cache\cohere-transcribe-2" mkdir "%~dp0models_cache\cohere-transcribe-2" >nul 2>&1
if not exist "%~dp0models_cache\cohere-transcribe-2\%~2" goto ENSURE_COHERE_FETCH
for %%A in ("%~dp0models_cache\cohere-transcribe-2\%~2") do if %%~zA GEQ %3 exit /b 0
:ENSURE_COHERE_FETCH
echo       Fetching %~4 ^(huggingface.co^)...
"%PY%" -c "import os,sys; sys.path.insert(0, os.getcwd()); import cohere_engine as c; from huggingface_hub import hf_hub_download; mid=r'%~1'; f=c.cohere_model_filename(mid); print('       fetching '+f, flush=True); hf_hub_download(repo_id=c.cohere_model_repo(mid), filename=f, local_dir=str(c.COHERE_CACHE))"
exit /b 0

:NEED_FILE
rem %1 path, %2 min bytes, %3 label
if not exist "%~1" goto NEED_FILE_MISS
for %%A in ("%~1") do if %%~zA LSS %~2 goto NEED_FILE_MISS
echo       OK      %~3
exit /b 0
:NEED_FILE_MISS
echo       MISSING %~3  ^(%~1^)
exit /b 1

:STAGE
if exist "%OUTDIR%" rmdir /s /q "%OUTDIR%" >nul 2>&1
if exist "%OUTDIR%" (
    echo       ERROR: could not clear %OUTDIR%
    exit /b 1
)
mkdir "%OUTDIR%\payload\source" >nul 2>&1
mkdir "%OUTDIR%\payload\wheels" >nul 2>&1
mkdir "%OUTDIR%\payload\python" >nul 2>&1
mkdir "%OUTDIR%\payload\models\cohere-transcribe-2" >nul 2>&1

echo       Source files...
rem Skip build debris from earlier runs (_pkg_*.tmp, _rar.log, cached
rem bytecode) so the payload only ever carries real source files.
if exist "%~dp0_pkg_ver.tmp" del /f /q "%~dp0_pkg_ver.tmp" >nul 2>&1
if exist "%~dp0_pkg_req.tmp" del /f /q "%~dp0_pkg_req.tmp" >nul 2>&1
if exist "%~dp0_pkg_base.tmp" del /f /q "%~dp0_pkg_base.tmp" >nul 2>&1
robocopy "%~dp0." "%OUTDIR%\payload\source" /E /NFL /NDL /NJH /NJS /XD "%~dp0venv" "%~dp0wheels" "%~dp0models_cache" "%~dp0python" "%~dp0logs" "%~dp0notes_audio" "%~dp0cache" "%~dp0__pycache__" "%~dp0.git" /XF "_rar.log" "_pkg_*.tmp" "*.pyc" "moonshine_config.json" "moonshine_config.pre-*.json" >nul 2>&1
if errorlevel 8 goto STAGE_FAIL
if not exist "%OUTDIR%\payload\source\cohere_engine.py" goto STAGE_FAIL

echo       Wheels...
robocopy "%~dp0wheels" "%OUTDIR%\payload\wheels" /E /NFL /NDL /NJH /NJS >nul 2>&1
if errorlevel 8 goto STAGE_FAIL

echo       Portable Python...
robocopy "%~dp0python" "%OUTDIR%\payload\python" /E /NFL /NDL /NJH /NJS >nul 2>&1
if errorlevel 8 goto STAGE_FAIL

echo       Cohere Transcribe 2 models...
copy /y "%~dp0models_cache\cohere-transcribe-2\cohere-transcribe-2.0-Q8_0.gguf" "%OUTDIR%\payload\models\cohere-transcribe-2\" >nul 2>&1
copy /y "%~dp0models_cache\cohere-transcribe-2\cohere-transcribe-2.0-nano-Q8_0.gguf" "%OUTDIR%\payload\models\cohere-transcribe-2\" >nul 2>&1
if not exist "%OUTDIR%\payload\models\cohere-transcribe-2\cohere-transcribe-2.0-Q8_0.gguf" goto STAGE_FAIL
if not exist "%OUTDIR%\payload\models\cohere-transcribe-2\cohere-transcribe-2.0-nano-Q8_0.gguf" goto STAGE_FAIL

copy /y "%~dp0apply_offline_update.bat" "%OUTDIR%\apply_offline_update.bat" >nul 2>&1
if not exist "%OUTDIR%\apply_offline_update.bat" goto STAGE_FAIL

copy /y "%~dp0offline_readme.txt" "%OUTDIR%\readme.txt" >nul 2>&1
if not exist "%OUTDIR%\readme.txt" goto STAGE_FAIL
exit /b 0

:STAGE_FAIL
echo       ERROR: staging failed. Check free disk space.
exit /b 1


rem ============================================================ errors
:NO_VENV
echo ERROR: venv\Scripts\python.exe not found.
echo        Run setup.bat (or run.bat) once on this machine first.
goto FAIL

:NO_VERSION
echo ERROR: could not read APP_VERSION from core\config.py.
goto FAIL

:AUDIT_ERR
echo.
echo ERROR: one or more dependency groups cannot be installed offline.
echo        Re-run this builder with internet access, or run setup.bat
echo        first so that wheels\ can be recreated.
goto FAIL

:PYTHON_ERR
echo.
echo ERROR: the portable Python runtime could not be prepared.
goto FAIL

:MODEL_ERR
echo.
echo ERROR: a Cohere model that must be bundled is missing ^(see above^).
echo        Check internet access on this builder machine, then retry.
goto FAIL

:STAGE_ERR
echo.
echo ERROR: could not stage the package.
goto FAIL

:NO_TAR
echo ERROR: tar.exe not found ^(needs Windows 10 1803+^).
echo        The folder %OUTDIR% is complete; zip it manually.
if not defined NO_PAUSE pause
exit /b 1

:ZIP_ERR
echo ERROR: archiving failed. The staged folder %OUTDIR% is complete;
echo        copy that folder itself, or compress it manually.
goto FAIL

:FAIL
echo.
if not defined NO_PAUSE pause
exit /b 1
