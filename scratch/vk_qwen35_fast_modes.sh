#!/bin/bash
# Engine-vs-oracle errors of --fast on Lavapipe with DP4A on and off.
cd ~/claude_zone/odana
echo -n "fast dp4a:   "; ODANA_VK_FAST=1 ODANA_VK_DEVICE=cpu PYTHONPATH=. .venv/bin/python scratch/vk_qwen35_error.py 2>&1 | tail -1
echo -n "fast nodp4a: "; ODANA_VK_NO_INT_DOT=1 ODANA_VK_FAST=1 ODANA_VK_DEVICE=cpu PYTHONPATH=. .venv/bin/python scratch/vk_qwen35_error.py 2>&1 | tail -1
