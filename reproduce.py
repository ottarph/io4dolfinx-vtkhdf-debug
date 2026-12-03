"""Time repeated io4dolfinx VTKHDF appends on a tetrahedral unit cube."""

import argparse
import csv
import sys
from pathlib import Path

import dolfinx
import h5py
import io4dolfinx
import numpy as np
from dolfinx import fem, mesh
from io4dolfinx.readers import create_geometry_function_space
from io4dolfinx.structures import ArrayData
from mpi4py import MPI


def append_data(field):
    """Expose this function's owned values in the mesh geometry's node order."""
    dofs = field.function_space.dofmap
    nodes = dofs.index_map
    components = dofs.index_map_bs
    return ArrayData(
        name=field.name,
        values=field.x.array.reshape(-1, components)[: nodes.size_local],
        global_shape=(nodes.size_global, components),
        local_range=nodes.local_range,
        type="Point",
        value_shape=tuple(field.ufl_shape),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .vtkhdf file")
    parser.add_argument("--subdivisions", type=int, default=24, help="cube subdivisions per axis")
    parser.add_argument("--writes", type=int, default=52, help="time steps to append")
    parser.add_argument("--scalar-only", action="store_true", help="write one scalar field per time step")
    parser.add_argument("--uncompressed", action="store_true", help="disable gzip and shuffle")
    args = parser.parse_args()
    if args.subdivisions < 1 or args.writes < 2 or args.output.suffix != ".vtkhdf":
        parser.error("use --subdivisions >= 1, --writes >= 2 and a .vtkhdf output path")

    comm = MPI.COMM_WORLD
    output_exists = args.output.exists() if comm.rank == 0 else None
    if comm.bcast(output_exists):
        parser.error(f"output already exists: {args.output}")

    linear = mesh.create_unit_cube(comm, args.subdivisions, args.subdivisions, args.subdivisions)
    degree_two = fem.coordinate_element(linear.topology.cell_type, 2)
    cube = fem.interpolate_geometry(linear, degree_two)
    p = fem.Function(create_geometry_function_space(cube, 1), name="p")
    if args.scalar_only:
        fields = (append_data(p),)
    else:
        vector_space = create_geometry_function_space(cube, 3)
        u = fem.Function(vector_space, name="u")
        v = fem.Function(vector_space, name="v")
        fields = tuple(append_data(f) for f in (u, v, p))
    nodes = cube.geometry.index_map()
    # The geometry interpolation numbers nodes in the same order as these array slices.
    np.testing.assert_array_equal(
        cube.geometry.input_global_indices[: nodes.size_local], np.arange(*nodes.local_range)
    )

    options = {} if args.uncompressed else {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    backend = io4dolfinx.get_backend("vtkhdf")
    if comm.rank == 0:
        mpi = MPI.Get_library_version().strip().splitlines()[0]
        print(
            f"DOLFINx={dolfinx.__version__} io4dolfinx={io4dolfinx.__version__} "
            f"h5py={h5py.__version__} HDF5={h5py.version.hdf5_version} mpio={h5py.get_config().mpi}\n"
            f"MPI={mpi} ranks={comm.size} cells={6 * args.subdivisions**3} nodes={nodes.size_global} "
            f"fields={len(fields)} filters={options}",
            file=sys.stderr,
            flush=True,
        )
        csv_out = csv.writer(sys.stdout)
        csv_out.writerow(("write", "time", "seconds", "file_bytes"))

    comm.Barrier()
    start = MPI.Wtime()
    io4dolfinx.write_mesh(args.output, cube, backend="vtkhdf", backend_args=options, on_input_mesh=True)
    mesh_seconds = comm.reduce(MPI.Wtime() - start, op=MPI.MAX)
    if comm.rank == 0:
        print(f"mesh_write_s={mesh_seconds:.6f}", file=sys.stderr, flush=True)

    for step in range(args.writes):
        t = step * 0.05
        if not args.scalar_only:
            u.interpolate(lambda x, t=t: np.vstack((np.sin(3 * x[0] + t), np.cos(4 * x[1] - t), x[2] + t)))
            v.interpolate(lambda x, t=t: np.vstack((x[1] - t, np.sin(5 * x[2] - t), np.cos(x[0] + x[2] + t))))
        p.interpolate(lambda x, t=t: np.cos(2 * x[0] * x[1] + t) + x[2])
        comm.Barrier()
        start = MPI.Wtime()
        for data in fields:
            backend.write_data(args.output, data, comm, t, io4dolfinx.FileMode.append, options)
        elapsed = comm.reduce(MPI.Wtime() - start, op=MPI.MAX)
        if comm.rank == 0:
            csv_out.writerow((step + 1, t, f"{elapsed:.6f}", args.output.stat().st_size))
            sys.stdout.flush()

    if comm.rank == 0:
        with h5py.File(args.output) as file:
            block = file["VTKHDF/mesh"]
            np.testing.assert_allclose(block["Steps/Values"][:], np.arange(args.writes) * 0.05)
            for data in fields:
                assert len(block["PointData"][data.name]) == args.writes * nodes.size_global
            values = block["PointData/p"]
            last = (args.writes - 1) * nodes.size_global
            assert not np.array_equal(values[:4], values[last : last + 4])
        print(f"Verified {args.writes} timestamps and changing values", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
