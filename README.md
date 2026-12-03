# VTKHDF append timing on a unit cube

The script creates a tetrahedral unit cube, interpolates a time-varying expression, and appends
the values through io4dolfinx's VTKHDF backend. It writes the quadratic mesh once. Each CSV row
gives the maximum rank-local write time for one frame. The timer excludes interpolation and
the initial mesh write. Afterward the script reads the timestamps and checks that the field
values changed.

## Smallest case tested

Two MPI ranks, 3,072 tetrahedra, one scalar field, 512 frames.

```bash
git clone https://github.com/ottarph/io4dolfinx-vtkhdf-debug.git
cd io4dolfinx-vtkhdf-debug
test_dir=$(mktemp -d)
conda run --no-capture-output -n fenicsx-env \
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    mpirun -bind-to core -n 2 python -u reproduce.py "$test_dir/cube.vtkhdf" \
    --subdivisions 8 --writes 512 --scalar-only > "$test_dir/timings.csv"
```

Add `--uncompressed` to disable gzip and shuffle. Omit `--scalar-only` to write two vector
fields and one scalar, with three backend calls per frame. Use a fresh output path for each run.

## Workstation results

Threadripper 3970X with local NVMe ext4. DOLFINx 0.11.0, io4dolfinx 2.2.0, MPI-enabled
h5py 3.16.0, HDF5 1.14.6, and MPICH 5.0.1. The benchmark used io4dolfinx 2.2.0 and
fenicsx-compat 0.7.0 installed with `pip --target --no-deps` in a separate directory
placed first on `PYTHONPATH`. The two-rank command above also passed in stock `fenicsx-env` with
io4dolfinx 2.1.0 (7.2 to 16.3 ms, early to late median). The VTKHDF backend
and HDF5 storage module files matched between the two installed versions.

Early median uses writes 2–11. Late median uses the final ten writes.

| Cells | Ranks | Fields | Frames | Filters | Early median | Late median | Final size | CSV |
|---:|---:|---:|---:|---|---:|---:|---:|---|
| 3,072 | 2 | 1 | 512 | gzip + shuffle | 7.3 ms | 16.5 ms | 14.2 MB | [samples](cube8-r2-scalar-compressed.csv) |
| 3,072 | 2 | 1 | 512 | none | 6.6 ms | 15.7 ms | 20.6 MB | [samples](cube8-r2-scalar-uncompressed.csv) |
| 3,072 | 24 | 1 | 512 | gzip + shuffle | 11.3 ms | 87.7 ms | 16.3 MB | [samples](cube8-r24-scalar.csv) |
| 3,072 | 24 | 3 | 512 | gzip + shuffle | 32.2 ms | 244.0 ms | 62.8 MB | [samples](cube8-r24-long.csv) |
| 82,944 | 8 | 3 | 120 | gzip + shuffle | 94.5 ms | 116.5 ms | 390.7 MB | [samples](cube24-r8.csv) |
| 750,000 | 24 | 3 | 52 | gzip + shuffle | 170.4 ms | 217.8 ms | 1944.5 MB | [samples](cube50-r24.csv) |
| 750,000 | 24 | 3 | 52 | none | 85.6 ms | 128.0 ms | 3048.1 MB | [samples](cube50-r24-uncompressed.csv) |

The two-rank scalar series shows increasing append time with or without compression.
At 24 ranks the same 3,072-cell cube shows a larger rise. The 750k-cell result
remains in the subsecond range on the workstation. The local test establishes the growth
pattern under ext4 and a different MPI/HDF5 stack from the cluster.
