#!/usr/bin/env bash
# Wait for a chain on this VM to finish, then run another (env AFTER=/content/m1_X.log, then m1_chain.sh with the rest of the env).
until grep -q M1_CHAIN_DONE "${AFTER:?}" 2>/dev/null; do sleep 30; done
bash /content/code/colab/m1_chain.sh
