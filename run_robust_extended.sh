#!/bin/bash
cd /d/project/TideQuant
uv run --no-sync tq robust configs/robust_extended.yaml > runs/robust_extended.log 2>&1
echo "EXIT=$?" >> runs/robust_extended.log
