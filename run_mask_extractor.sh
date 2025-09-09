#!/bin/bash

export CUDA_VISIBLE_DEVICES=2

# Change to the app directory
cd /working/style-transfer/VideoPainter/app

# Run the mask extractor app
python mask_extractor.py
