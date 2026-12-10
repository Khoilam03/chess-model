@echo off
rem Full pipeline: download games -> encode -> supervised training -> self-play.
rem Safe to stop (close the window) and rerun: each step resumes or is skipped when done.
rem Progress: runs\pipeline.log, plus one log per step in runs\.
setlocal
cd /d "%~dp0.."
set PY=C:\Users\khoil\anaconda3\envs\chess\python.exe
set PYTHONUNBUFFERED=1
set MONTH=2019-01
set PGN=data\pgn\lichess_%MONTH%.pgn.zst
if not exist data\pgn mkdir data\pgn
if not exist runs mkdir runs

if not exist %PGN%.done (
  call :log "downloading Lichess %MONTH%"
  curl.exe -sSfL -C - -o %PGN% https://database.lichess.org/standard/lichess_db_standard_rated_%MONTH%.pgn.zst || goto :fail
  echo ok> %PGN%.done
)

if not exist data\supervised\.done (
  call :log "encoding games into data\supervised"
  if exist data\supervised rmdir /s /q data\supervised
  "%PY%" -m chessnet.prepare_data %PGN% --out data\supervised --min-elo 2000 >> runs\prepare_data.log 2>&1 || goto :fail
  echo ok> data\supervised\.done
)

if not exist runs\supervised\model.pt (
  call :log "supervised training (see runs\train_supervised.log)"
  "%PY%" -m chessnet.train_supervised --data data\supervised --out runs\supervised --epochs 2 --resume >> runs\train_supervised.log 2>&1 || goto :fail
)

call :log "self-play (see runs\selfplay.log); runs until this window is closed"
"%PY%" -m chessnet.selfplay --init runs\supervised\model.pt --run runs\selfplay --sup-data data\supervised >> runs\selfplay.log 2>&1 || goto :fail
call :log "self-play finished all generations"
exit /b 0

:fail
call :log "FAILED - see the step's log in runs\"
exit /b 1

:log
echo [%date% %time%] %~1
echo [%date% %time%] %~1>> runs\pipeline.log
exit /b 0
