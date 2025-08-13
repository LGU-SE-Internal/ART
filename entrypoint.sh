#!/bin/bash -ex
export ALGORITHM=${ALGORITHM:-ART}
LOGURU_COLORIZE=0 .venv/bin/python main.py