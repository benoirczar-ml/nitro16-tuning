#!/bin/bash
# install.sh -- kopiuje skrypty, konfiguracje i jednostki systemd; nic nie wlacza bez potwierdzenia
set -e
[ "$EUID" -eq 0 ] || { echo "uruchom przez sudo"; exit 1; }
D=$(dirname "$(readlink -f "$0")")
install -m 755 "$D"/bin/* /usr/local/bin/
for c in cpu-tune gpu-tune; do [ -e /etc/$c.conf ] || install -m 644 "$D/conf/$c.conf" /etc/; done
install -m 644 "$D"/systemd/* /etc/systemd/system/
systemctl daemon-reload
read -rp "Wlaczyc uslugi teraz? [t/N] " a
[ "$a" = t ] && systemctl enable --now cpu-tune gpu-tune tryb-sync powerd-watchdog.timer gpu-tune-suspend gpu-tune-resume
echo "gotowe; sprawdz: tryb status"
