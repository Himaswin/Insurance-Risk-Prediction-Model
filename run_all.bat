@echo off
REM Activate venv and run the pipeline
call .venv\Scripts\activate

python src\00_download.py
python src\01_prepare.py
python src\02_frequency_models.py
python src\03_severity_models.py
python src\04_tweedie.py
python src\05_eval_and_export.py
