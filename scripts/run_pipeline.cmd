@echo off
rem Full pipeline: download games -> encode -> supervised training -> training games against Stockfish.
rem Safe to stop (close the window) and rerun: each step resumes or is skipped when done.
rem Progress: runs\pipeline.log, plus one log per step in runs\.
setlocal
cd /d "%~dp0.."
set PY=C:\Users\khoil\anaconda3\envs\chess\python.exe
set PYTHONUNBUFFERED=1
set MONTH=2019-01
rem Stockfish level for the first round against it; later rounds adjust it automatically.
set SF_START=2200
rem Learning rate for the Stockfish rounds: 2e-4 until round 36, lowered when strength plateaued.
set LR=5e-5
set SF=tools\stockfish_dl\stockfish\stockfish-windows-x86-64-universal.exe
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

if not exist %SF% (
  call :log "downloading Stockfish 19"
  if not exist tools\stockfish_dl mkdir tools\stockfish_dl
  curl.exe -sSfL -o tools\stockfish_dl\sf.zip https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-windows-x86-64-universal.zip || goto :fail
  tar -xf tools\stockfish_dl\sf.zip -C tools\stockfish_dl || goto :fail
)

call :log "training games against Stockfish (see runs\selfplay.log); runs until this window is closed"
"%PY%" -m chessnet.selfplay --init runs\supervised\model.pt --run runs\selfplay --sup-data data\supervised --opponent stockfish --stockfish-path %SF% --stockfish-elo %SF_START% --lr %LR% >> runs\selfplay.log 2>&1 || goto :fail
call :log "training finished all generations"
exit /b 0

:fail
call :log "FAILED - see the step's log in runs\"
exit /b 1

:log
echo [%date% %time%] %~1
echo [%date% %time%] %~1>> runs\pipeline.log
exit /b 0
