#!/bin/bash
# mon.sh <sekundy> -- probkowanie co 1 s
nvidia-smi --query-gpu=timestamp,pstate,clocks.gr,clocks.mem,power.draw,enforced.power.limit,temperature.gpu,utilization.gpu,clocks_event_reasons.active --format=csv,noheader -l 1 & P=$!; sleep $1; kill $P
