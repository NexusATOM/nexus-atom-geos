# Interrupted precision follow-up: excluded from performance results

This is the allowlisted export of the registered
`ppm-fresh-fortran-precision-20261017b-ppm-combined-1` run. It consumed five
physical inference calls. Its first generated JAX candidate passed all 1,368
development checks, but the driver did not wrap this new registration schema
with the registered Fortran/JAX profiler. An AccelerationAgent proposal was
generated without the required baseline measurement. The operator stopped the
run before approving or executing that proposal. The trial is recorded as
`driver_failed` and contributes **no speedup or accepted translation result**.

The [summary](summary.json), saved requests, responses, candidate and
development result support the incident account. The unexecuted optimization
proposal is preserved as a proposal only. The driver correction and a new
registration produced the separate [20261017c result](../ppm-fresh-fortran-precision-20261017c/README.md).
