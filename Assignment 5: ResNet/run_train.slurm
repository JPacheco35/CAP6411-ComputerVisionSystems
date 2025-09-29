#!/bin/bash
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding

#SBATCH --time=48:00:00
#SBATCH --job-name=CAP-6411-Assignment5
#SBATCH --error=training.err
#SBATCH --output=training.out

#SBATCH --mem=32G
#SBATCH --constraint=gpu32

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1


#SBATCH --mail-type=BEGIN,END,FAIL # Send me email for various states
#SBATCH --mail-user jo208746@ucf.edu # Use this address

module load anaconda/anaconda-2023.09

source venv/bin/activate

srun python train.py

deactivate

module purge