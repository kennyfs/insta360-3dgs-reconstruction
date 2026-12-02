#!/usr/bin/env bash
# Log the phone's temperatures and battery current over adb while a bench runs:
#   phone_log.sh SECONDS [INTERVAL] > run.csv
# Columns: seconds, skin temperature (the value Android throttles on), SoC and battery temperature in deg C,
# thermal status (0 = none), battery current in mA and voltage in mV. With the charger unplugged the current is
# the whole phone's draw, which shows a change within seconds; temperature needs minutes.
set -euo pipefail
dur=${1:?seconds}; step=${2:-5}
echo "t_s,skin_c,soc_c,battery_c,status,current_ma,voltage_mv"
t0=$(date +%s)
while :; do
  now=$(( $(date +%s) - t0 ))
  [ "$now" -gt "$dur" ] && break
  adb shell 'dumpsys thermalservice; echo "CUR $(cat /sys/class/power_supply/battery/current_now)"; echo "VOLT $(cat /sys/class/power_supply/battery/voltage_now)"' |
    awk -v t="$now" '
      function val(s) { match(s, /mValue=[-0-9.]+/); return substr(s, RSTART + 7, RLENGTH - 7) }
      /^Thermal Status:/ { st = $3 }
      /Current temperatures from HAL/ { hal = 1 } /Current cooling devices/ { hal = 0 }   # the cached list above it is stale
      hal && /mName=VIRTUAL-SKIN,/ { skin = val($0) } hal && /mName=soc_therm,/ { soc = val($0) } hal && /mName=battery,/ { bat = val($0) }
      /^CUR/ { cur = $2 / 1000 } /^VOLT/ { volt = $2 / 1000 }
      END { printf "%d,%.1f,%.1f,%.1f,%s,%.0f,%.0f\n", t, skin, soc, bat, st, cur, volt }'
  sleep "$step"
done
