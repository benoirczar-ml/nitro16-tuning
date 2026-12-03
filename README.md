# nitro16-tuning

Strojenie laptopa **Acer Nitro 16 (AN16-41, Ryzen 7 7840HS + RTX 4060 Laptop)** pod Ubuntu: podkręcenie i undervolt GPU, odblokowanie pełnej przepustowości rdzeni tensorowych, limity CPU chroniące wspólny radiator oraz jeden przełącznik trybu dla całej platformy.

> **EN:** Linux tuning for Acer Nitro 16 (Ryzen 7840HS + RTX 4060 Laptop): GPU overclock/undervolt via NVML, tensor-core unlock (up to 1.93× TF32/FP8/BF16 throughput), ryzenadj CPU power caps to keep the shared heatsink cool, and one switch that syncs CPU/GPU profiles with the GNOME power mode. Measured results included.

## Wyniki w skrócie

| Co | Fabrycznie | Po strojeniu | Zmiana |
|---|---|---|---|
| Zegar GPU pod obciążeniem | 2490 MHz, 72 °C | 2700 MHz, 66 °C | +8%, **chłodniej o 6 °C** |
| Qwen3.5-9B Q4 – generowanie (tg) | 41,8 t/s | 50,4 t/s | **+20%** |
| Qwen3.5-9B Q4 – prompt (pp512) | 2177 t/s | 2425 t/s | +11% |
| Przepustowość VRAM | 221 GB/s | 286 GB/s | +29% |
| TF32 tensor | 15,1 TFLOPS | 29,1 TFLOPS | **×1,93** |
| FP8 e4m3 tensor | 60,0 TFLOPS | 115,3 TFLOPS | **×1,92** |
| BF16 tensor (akum. FP32) | 30,8 TFLOPS | 56,9 TFLOPS | **×1,85** |
| FP16 tensor (akum. FP32) | 30,8 TFLOPS | 53,9 TFLOPS | ×1,75 |

Pełne logi: [`results/`](results/) (A = fabrycznie, B = profil po strojeniu, C = po odblokowaniu tensorów).

## Co tu jest

### GPU: zegar + undervolt (`bin/gpu-tune`)
Na laptopie nie da się zmienić limitu mocy ani bezpośrednio napięcia. Undervolt robi się więc pośrednio: **offset krzywej V/F (+250 MHz) + blokada maksymalnego zegaru** (`nvidia-smi -lgc`). Karta osiąga ten sam lub wyższy zegar przy niższym napięciu, a przez to jest chłodniejsza i stabilniej trzyma takt. Pamięć: +2700 (9201 MHz). Ustawienie 9501 MHz dawało błędy VRAM na gorąco w memtest_vulkan, więc zostało odrzucone.

### Odblokowanie tensorów (zewnętrzny moduł)
GeForce ma celowo przyciętą o połowę przepustowość tensorów przy akumulacji FP32 (FP16/BF16/TF32/FP8). Użyłem modułu jądra [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) (GPL-2.0; nie jest częścią tego repo), podpisanego kluczem MOK, więc **Secure Boot zostaje włączony**.

Uczciwie: llama.cpp z kwantyzacją Q4 już wcześniej szła najszybszymi ścieżkami (INT8 / FP16-akum.), więc jej unlock daje prawie nic. Zysk widać w PyTorch / fine-tuningu BF16, TF32, FP8 (vLLM, TensorRT) i generowaniu obrazów.

### CPU: limity mocy i zegara (`bin/cpu-tune`)
CPU i GPU dzielą jeden radiator. Bez limitu CPU podgrzewa kartę i oba układy zaczynają dławić. `cpu-tune` przez **ryzenadj** ustawia STAPM/FAST/SLOW i temperaturę TCTL oraz obcina maksymalny zegar (np. 4,4 GHz zamiast krótkich skoków boostu). Działa jako usługa ze strażnikiem, który co 15 s przywraca limity, jeśli firmware je nadpisze.

| Profil | Moc CPU | TCTL | Max zegar | GPU lock |
|---|---|---|---|---|
| wydajny | 70 W | 95 °C | 4400 MHz | 2700 MHz |
| zrównoważony | 45 W | 90 °C | 3800 MHz | 2625 MHz |
| cichy | 45 W | 85 °C | 3000 MHz | 2475 MHz |

### Jeden przełącznik (`bin/tryb`, `bin/tryb-sync`)
`tryb-sync` śledzi profil platformy (`/sys/firmware/acpi/platform_profile`, czyli przełącznik „Tryb zasilania” w GNOME) i ustawia pasujące profile CPU i GPU. Dzięki temu „wydajny” naprawdę oznacza wydajność dla całego laptopa.

```
tryb wydajny | zrownowazony | cichy | status
```

### Poprawki błędów sterownika
- **`powerd-watchdog`**: po starcie systemu `nvidia-powerd` potrafi trzymać kartę w P3 (780 MHz) z flagami SW Power Cap + SW Thermal. Strażnik co minutę wykrywa ten stan i restartuje usługę.
- **`gpu-tune-suspend` / `gpu-tune-resume`**: przed uśpieniem przywraca zegary fabryczne, a po wybudzeniu ponownie nakłada profil.

### Benchmarki (`bench/`)
- `gpubench.cu`: własny benchmark CUDA (cuBLAS/cuBLASLt + własne kernele). Mierzy FP32, FP16, TF32, BF16, FP8, INT8, VRAM, L2 i PCIe, a przy każdym teście zapisuje zegar, moc i temperaturę.
- `burn.py`: obciążenie FP32 FMA przez CUDA driver API do testów stabilności.
- `run_all.sh`: cały zestaw plus `llama-bench`.

```
nvcc -O3 -arch=sm_89 -lcublas -lcublasLt -o bench/gpubench bench/gpubench.cu
```

## Instalacja

Wymaga: `ryzenadj` + moduł `ryzen_smu`, sterownika NVIDIA z `nvidia-persistenced`, Pythona z `pynvml` (ścieżka w zmiennej `PY` w `gpu-tune`) i `power-profiles-daemon`.

```
sudo ./install.sh
```

Wartości w `conf/` są dobrane pod **mój** egzemplarz. Każda karta i procesor są inne, więc zacznij od niższych offsetów i sprawdzaj stabilność (memtest_vulkan, `bench/burn.py`).

> Używasz na własną odpowiedzialność. Podkręcanie i zmiana limitów mocy mogą prowadzić do niestabilności.

## Powiązane
- [acer-nitro16-linuwu-fan-curve](https://github.com/benoirczar-ml/acer-nitro16-linuwu-fan-curve): własna krzywa wentylatorów dla tego laptopa.

## Licencja
MIT (dotyczy skryptów z tego repo; gpu-unlock ma własną licencję GPL-2.0).
