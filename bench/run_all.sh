#!/bin/bash
# run_all.sh <etykieta> [szybko]  -- caly zestaw: gpubench + llama-bench (9B w calosci na GPU, 35B-A3B jak w llama-agent)
L=$1; D=$(dirname $(readlink -f $0))/results; mkdir -p $D; O=$D/$L.txt
LB=${LB:-llama-bench}; M=${MODELS:-$HOME/models}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
{
echo "### $L  $(date '+%F %T')"
echo "profil=$(cat /sys/firmware/acpi/platform_profile) powerd=$(systemctl is-active nvidia-powerd) $(sudo /usr/local/bin/gpu-tune status 2>/dev/null | sed -n 2p)"
nvidia-smi --query-gpu=enforced.power.limit,pstate --format=csv,noheader
echo "--- gpubench"; $(dirname $(readlink -f $0))/gpubench 3
echo "--- llama-bench Qwen3.5-9B Q4_K_M (100% GPU)"
$LB -m $M/Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -fa on -p 512,4096 -n 128 -r 3 -o md 2>/dev/null
echo "--- llama-bench Qwen3.6-35B-A3B (config llama-agent: ncmoe 38)"
$LB -m $M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -ngl 99 -ncmoe 38 -fa on -ctk q8_0 -ctv q8_0 -ub 4096 -b 4096 -t 8 -p 4096 -n 128 -r 2 -o md 2>/dev/null
echo "### koniec $(date '+%T')"
} > $O 2>&1
echo DONE >> $O
