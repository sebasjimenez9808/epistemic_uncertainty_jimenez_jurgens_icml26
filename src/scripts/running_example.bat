@echo off
setlocal enabledelayedexpansion

set base_seeds=50 100 150 200 250 300 350 400 450 500 550 600 650 700 750
set train=250 1000
set max_epochs=1000

REM === Main experiments for all models with base seeds and standard epochs ===
for %%S in (%base_seeds%) do (
    echo Running with seed %%S

    for %%T in (%train%) do (
        echo Running with n_samples %%T

        REM Determine batch size
        set bs=32
        if %%T==10 (
            set bs=10
        ) else if %%T==500 (
            set bs=64
        )

        for %%E in (%max_epochs%) do (
            echo Running: seed=%%S, n_samples_train=%%T, batch_size=!bs!, max_epochs=%%E

            REM Standard model runs
            python scripts/run_experiment.py --model DeepEnsemble --model_type mlp --dataset sine_data --devices 5 --accelerator cpu --learning_rate 0.009 --prediction_samples 10 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs %%E --early_stopping False
            python scripts/run_experiment.py --model MCDropoutNet --model_type mlp --dataset sine_data --devices 5 --accelerator cpu --learning_rate 0.002 --dropout_rate 0.2 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs %%E --early_stopping False
            python scripts/run_experiment.py --model ViELBONet --model_type mlp --dataset sine_data --devices 5 --accelerator cpu --learning_rate 0.005 --beta 5 --num_mc_samples_train 10 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs %%E --early_stopping False
            python scripts/run_experiment.py --model GP --model_type variational_gp --dataset sine_data --devices 5 --accelerator cpu --learning_rate 0.0005 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs %%E --early_stopping False --prediction_samples 500
            python scripts/run_experiment.py --model EDL --model_type mlp --dataset sine_data --devices 5 --accelerator cpu --learning_rate 0.00028 --lambda_reg 0.01 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs %%E --early_stopping False
        )

        REM Extended run for GP (4000)
        echo Running GP extended: seed=%%S, n_samples_train=%%T, max_epochs=4000
        python scripts/run_experiment.py --model GP --model_type variational_gp --dataset sine_data --devices 1 --accelerator cpu --learning_rate 0.0005 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs 4000 --early_stopping False --prediction_samples 500

        REM Extended run for EDL (5000)
        echo Running EDL extended: seed=%%S, n_samples_train=%%T, max_epochs=5000
        python scripts/run_experiment.py --model EDL --model_type mlp --dataset sine_data --devices 1 --accelerator cpu --learning_rate 0.00028 --lambda_reg 0.01 --seed_train %%S --n_samples_train %%T --batch_size !bs! --max_epochs 5000 --early_stopping False

    )
)

REM Define training sizes and corresponding batch sizes
set n_samples_list=500
set batch_sizes=128

REM HMCNet max_epochs values
set hmc_epochs_list=1000 2000 3000

REM LaplaceNet max_epochs values
set laplace_epochs_list=200 400 800

REM Store n_samples and batch_sizes in arrays
set i=0
for %%N in (%n_samples_list%) do (
    set /a i+=1
    set n_samples[!i!]=%%N
)
set i=0
for %%B in (%batch_sizes%) do (
    set /a i+=1
    set batch_size[!i!]=%%B
)

REM Store max_epochs for HMCNet and LaplaceNet
set i=0
for %%E in (%hmc_epochs_list%) do (
    set /a i+=1
    set hmc_epochs[!i!]=%%E
)
set i=0
for %%E in (%laplace_epochs_list%) do (
    set /a i+=1
    set laplace_epochs[!i!]=%%E
)

REM Loop over data configs
for /L %%I in (1,1,4) do (
    for %%S in (%seeds%) do (

        REM Get current data config
        set ns=!n_samples[%%I]!
        set bs=!batch_size[%%I]!

        REM Loop over HMCNet epoch values
        for /L %%E in (1,1,3) do (
            set ep=!hmc_epochs[%%E]!
            echo Running HMCNet: seed=%%S, n_samples_train=!ns!, batch_size=!bs!, max_epochs=!ep!
            python scripts/run_experiment.py --model HMCNet --model_type mlp --dataset sine_data --devices 1 --accelerator cpu --learning_rate 0.00015 --seed_train %%S --n_samples_train !ns! --batch_size !bs! --max_epochs !ep! --early_stopping False --steps_per_sample 200
        )

        REM Loop over LaplaceNet epoch values
        for /L %%E in (1,1,3) do (
            set ep=!laplace_epochs[%%E]!
            echo Running LaplaceNet: seed=%%S, n_samples_train=!ns!, batch_size=!bs!, max_epochs=!ep!
            python scripts/run_experiment.py --model LaplaceNet --model_type mlp --dataset sine_data --devices 1 --accelerator cpu --learning_rate 0.005 --seed_train %%S --n_samples_train !ns! --batch_size !bs! --max_epochs !ep! --early_stopping False
        )

    )
)

echo Done!
pause

python scripts/run_experiment.py --model DeepEnsemble --model_type mlp --dataset taxi_data --devices 1 --accelerator cpu --learning_rate 0.009 --seed_train 42 --batch_size 64 --max_epochs 100 --early_stopping False --train_subset 0.4
python scripts/run_experiment.py --model DeepEnsemble --model_type mlp --dataset binary_data --devices 5 --accelerator cpu --learning_rate 0.009 --prediction_samples 10 --seed_train 42 --n_samples_train 100 --batch_size 32 --max_epochs 250 --early_stopping False

python scripts/running_in_script.py --model HMCNet --devices 6 --seed 42
