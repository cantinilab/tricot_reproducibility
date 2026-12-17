#!/bin/bash

bash benchmark_launchers/benchmark_maestro_nt.sh || exit $?
bash benchmark_launchers/benchmark_maestro_nc.sh || exit $?
bash benchmark_launchers/benchmark_maestro_dropout.sh || exit $?
bash benchmark_launchers/benchmark_maestro_real.sh || exit $?
