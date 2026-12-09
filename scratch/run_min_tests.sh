#!/usr/bin/env bash
# Minimal Lavapipe checks of the portability branch (no GPU): device profile
# tests and one vision encode case with the default and a tuned
# element_threads. usage: bash scratch/run_min_tests.sh
cd ~/claude_zone/odana-portable
P=~/claude_zone/odana/.venv/bin/python
ODANA_TEST_DEVICE=lavapipe timeout 900 $P -m pytest -q -p no:cacheprovider tests/test_vk_device_profile.py 2>&1 | tail -2
case='tests/test_qwen35_vision.py::test_encode_patches[vulkan-4-6]'
timeout 900 $P -m pytest -q -p no:cacheprovider "$case" 2>&1 | tail -2
ODANA_VK_TUNE=element_threads=64 timeout 900 $P -m pytest -q -p no:cacheprovider "$case" 2>&1 | tail -2
