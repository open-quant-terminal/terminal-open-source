@echo off
chcp 65001 >nul
title Terminal Open Source
cd /d "%~dp0"
set "OPENTERMINAL_APP=%~dp0."
set "AGAIN="
echo Terminal Open Source est ouvert dans ton navigateur. Garde cette fenetre ouverte, ferme-la pour l'arreter.
:go
set /p V=<current.txt
"versions\%V%\Scripts\python.exe" -m openterminal %AGAIN% %*
set CODE=%errorlevel%
if "%CODE%"=="75" (set "AGAIN=--no-browser" & goto go)
if "%CODE%"=="0" exit /b 0
if not exist pending.txt goto end
if not exist previous.txt goto end
echo La nouvelle version n'a pas demarre. Retour a la version precedente.
del pending.txt
copy /y previous.txt current.txt >nul
goto go
:end
echo.
echo Le terminal s'est arrete (code %CODE%).
pause
exit /b %CODE%
