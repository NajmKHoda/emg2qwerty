#!/bin/bash

tmux new -s train -c ~/repo/emg2qwerty -d "python -m emg2qwerty.train \
    +experiment=$1.yaml \
    hydra.run.dir=logs/$2"

tmux attach -t train
