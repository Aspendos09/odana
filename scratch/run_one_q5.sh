#!/bin/bash
cd ~/claude_zone/odana
for r in 512 256; do XQ5=$r PYTHONPATH=. .venv/bin/python scratch/q35_steps_one_q5.py 2>&1 | tail -2; done
