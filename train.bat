@echo off
setlocal enabledelayedexpansion

echo ===============================================================================
echo                AEROVISION AI - MODEL TRAINING PIPELINE RUNNER
echo ===============================================================================
echo.

:: 1. Environment Verification
echo [1/4] Verifying Python and PyTorch Environment...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)

python -c "import torch, torchvision, sklearn, PIL, matplotlib; print('[OK] Core deep-learning libraries verified. PyTorch version:', torch.__version__)"
if errorlevel 1 (
    echo [ERROR] Required dependencies are missing.
    pause
    exit /b 1
)

:: 2. Hardware and Resource Inspection
echo.
echo [2/4] Inspecting Compute Hardware...
python -c "import torch; print('[INFO] Device detected:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU Only'); print('[INFO] CUDA Available:', torch.cuda.is_available())"
python services/hardware.py
echo.

:: 3. Dataset Manifest Verification
echo [3/4] Verifying Dataset Manifests...
if not exist "datasets\manifests\uc_merced\train_manifest.csv" (
    echo [INFO] UC Merced manifests missing. Generating now...
    python scripts/prepare_datasets.py uc_merced
) else (
    echo [OK] UC Merced manifests verified.
)

if not exist "datasets\manifests\nwpu_resisc45\train_manifest.csv" (
    echo [INFO] NWPU-RESISC45 manifests missing. Generating now...
    python scripts/prepare_datasets.py nwpu_resisc45
) else (
    echo [OK] NWPU-RESISC45 manifests verified.
)
echo.

:: 4. Parse Arguments and Launch Coordinated Training
echo [4/4] Launching Training Workflow...
set DATASET=uc_merced
set EPOCHS=20
set BATCH_SIZE=32
set ARCHITECTURES=ResNet50,VGG16,EfficientNet-B0
set SMOKE_TEST_FLAG=

:parse_args
if "%~1"=="" goto run_training
if /i "%~1"=="smoke" (
    set SMOKE_TEST_FLAG=--smoke_test
    set EPOCHS=1
    set BATCH_SIZE=16
    shift
    goto parse_args
)
if /i "%~1"=="--smoke-test" (
    set SMOKE_TEST_FLAG=--smoke_test
    set EPOCHS=1
    set BATCH_SIZE=16
    shift
    goto parse_args
)
if /i "%~1"=="--smoke_test" (
    set SMOKE_TEST_FLAG=--smoke_test
    set EPOCHS=1
    set BATCH_SIZE=16
    shift
    goto parse_args
)
if /i "%~1"=="--dataset" (
    set DATASET=%~2
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--epochs" (
    set EPOCHS=%~2
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--batch_size" (
    set BATCH_SIZE=%~2
    shift
    shift
    goto parse_args
)
shift
goto parse_args

:run_training
echo ===============================================================================
echo Target Dataset:    %DATASET%
echo Epochs:            %EPOCHS%
echo Batch Size:        %BATCH_SIZE%
echo Architectures:     %ARCHITECTURES%
if defined SMOKE_TEST_FLAG (
    echo Mode:              SMOKE TEST - PIPELINE VERIFICATION ONLY
) else (
    echo Mode:              FULL RESEARCH BENCHMARK
)
echo ===============================================================================
echo.

python -u ml/train_all.py --dataset %DATASET% --epochs %EPOCHS% --batch_size %BATCH_SIZE% --architectures %ARCHITECTURES% %SMOKE_TEST_FLAG%

if errorlevel 1 (
    echo.
    echo [ERROR] Training run encountered an unhandled failure.
    pause
    exit /b 1
)

echo.
echo ===============================================================================
echo                AEROVISION AI - TRAINING WORKFLOW COMPLETED
echo ===============================================================================
echo Model checkpoints saved in:   models\%DATASET%\
echo Evaluation metrics saved in:  metrics\%DATASET%\
echo Comparison artifacts saved:   metrics\%DATASET%\<experiment_id>\comparison\
echo ===============================================================================
